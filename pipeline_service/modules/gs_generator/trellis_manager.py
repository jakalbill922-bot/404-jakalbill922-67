from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Optional
import io

import torch
from PIL import Image, ImageStat

from config.settings import TrellisConfig
from logger_config import logger
from libs.trellis.pipelines import TrellisImageTo3DPipeline
from schemas import TrellisResult, TrellisRequest, TrellisParams
from modules.confidence_scorer import ConfidenceScorer
import open3d as o3d
from plyfile import PlyData, PlyElement
import numpy as np
class TrellisService:
    def __init__(self, settings: TrellisConfig):
        self.settings = settings
        self.pipeline: Optional[TrellisImageTo3DPipeline] = None
        self.fallback_pipelines: list[TrellisImageTo3DPipeline] = []
        self.gpu = settings.gpu
        self.default_params = TrellisParams.from_settings(self.settings)
        self.confidence_scorer = ConfidenceScorer(threshold=settings.confidence_threshold)

    async def startup(self) -> None:
        logger.info("Loading Trellis pipeline...")
        os.environ.setdefault("ATTN_BACKEND", "flash-attn")
        os.environ.setdefault("SPCONV_ALGO", "native")

        if torch.cuda.is_available():
            torch.cuda.set_device(self.gpu)

        # Load primary pipeline
        self.pipeline = TrellisImageTo3DPipeline.from_pretrained(
            self.settings.model_id
        )
        self.pipeline.cuda()
        logger.success(f"Primary Trellis pipeline loaded: {self.settings.model_id}")
        
        # Load fallback pipelines if configured
        if self.settings.use_fallback and self.settings.fallback_models:
            for i, fallback_model_id in enumerate(self.settings.fallback_models):
                # Skip if same as primary
                if fallback_model_id == self.settings.model_id:
                    logger.info(f"Skipping fallback {i} (same as primary)")
                    continue
                
                try:
                    logger.info(f"Loading fallback model {i}: {fallback_model_id}")
                    fallback_pipeline = TrellisImageTo3DPipeline.from_pretrained(fallback_model_id)
                    fallback_pipeline.cuda()
                    self.fallback_pipelines.append(fallback_pipeline)
                    logger.success(f"Fallback model {i} loaded")
                except Exception as e:
                    logger.error(f"Failed to load fallback model {i}: {e}")
        
        logger.success("Trellis pipeline ready.")

    async def shutdown(self) -> None:
        self.pipeline = None
        logger.info("Trellis pipeline closed.")

    def is_ready(self) -> bool:
        return self.pipeline is not None

    def generate(
        self,
        request: TrellisRequest,
    ) -> TrellisResult:
        if not self.pipeline:
            raise RuntimeError("Trellis pipeline not loaded.")

        image_rgb = request.image.convert("RGB")
        logger.info(f"Generating Trellis {request.seed=} and image size {request.image.size}")

        params = self.default_params.overrided(request.params)

        # Generate with primary model
        primary_result, primary_confidence = self._generate_with_pipeline(
            self.pipeline, 
            image_rgb, 
            request.seed, 
            params,
            "primary"
        )
        
        # Check if fallback should be tried
        if (self.settings.use_fallback and 
            self.fallback_pipelines and 
            self.confidence_scorer.should_retry_with_fallback(primary_confidence)):
            
            logger.info("Trying fallback model for better results...")
            
            # Try first fallback model
            fallback_result, fallback_confidence = self._generate_with_pipeline(
                self.fallback_pipelines[0],
                image_rgb,
                request.seed,
                params,
                "fallback"
            )
            
            # Select best result
            selected_idx = self.confidence_scorer.compare_results(
                primary_confidence,
                fallback_confidence,
                primary_result.ply_file,
                fallback_result.ply_file
            )
            
            return fallback_result if selected_idx == 1 else primary_result
        
        return primary_result
    
    def _generate_with_pipeline(
        self,
        pipeline: TrellisImageTo3DPipeline,
        image_rgb: Image.Image,
        seed: int,
        params: TrellisParams,
        model_name: str = "model"
    ) -> tuple[TrellisResult, float]:
        """
        Generate with a specific pipeline and return result + confidence score.
        
        Args:
            pipeline: The Trellis pipeline to use
            image_rgb: RGB image
            seed: Random seed
            params: Generation parameters
            model_name: Name for logging
            
        Returns:
            Tuple of (TrellisResult, confidence_score)
        """
        buffer = None
        start = time.time()
        try:
            outputs = pipeline.run(
                image_rgb,
                seed=seed,
                sparse_structure_sampler_params={
                    "steps": params.sparse_structure_steps,
                    "cfg_strength": params.sparse_structure_cfg_strength,
                },
                slat_sampler_params={
                    "steps": params.slat_steps,
                    "cfg_strength": params.slat_cfg_strength,
                },
                preprocess_image=False,
                formats=["gaussian"],
                num_oversamples=params.num_oversamples,
            )

            generation_time = time.time() - start
            gaussian = outputs["gaussian"][0]
            temp_ply = "temp_before_refine.ply"
            gaussian.save_ply(temp_ply)
            
            pcd = o3d.io.read_point_cloud(temp_ply)
            num_points_before = len(pcd.points)
            
           
            pcd_filtered, inlier_indices = pcd.remove_statistical_outlier(
                nb_neighbors=20,
                std_ratio=2.0
            )
            
            num_points_after = len(pcd_filtered.points)
            removed_points = num_points_before - num_points_after
            
            logger.warning(f"Outlier removal: {removed_points} points removed ({removed_points/num_points_before*100:.1f}%)")
            
            inlier_mask = np.array(inlier_indices)
            
            plydata = PlyData.read(temp_ply)
            vertex = plydata['vertex']
            
            filtered_vertex = vertex[inlier_mask]
            
            refined_ply = temp_ply.replace('.ply', '_refined.ply')
            new_vertex = PlyElement.describe(filtered_vertex, 'vertex')
            PlyData([new_vertex], text=False).write(refined_ply)
            
            try:
                mask_torch = torch.tensor(inlier_mask, dtype=torch.bool, device=gaussian.device)
                if hasattr(gaussian, '_xyz') and gaussian._xyz is not None:
                    gaussian._xyz = gaussian._xyz[mask_torch]
                if hasattr(gaussian, '_features_dc') and gaussian._features_dc is not None:
                    gaussian._features_dc = gaussian._features_dc[mask_torch]
                if hasattr(gaussian, '_features_rest') and gaussian._features_rest is not None:
                    gaussian._features_rest = gaussian._features_rest[mask_torch]
                if hasattr(gaussian, '_scaling') and gaussian._scaling is not None:
                    gaussian._scaling = gaussian._scaling[mask_torch]
                if hasattr(gaussian, '_rotation') and gaussian._rotation is not None:
                    gaussian._rotation = gaussian._rotation[mask_torch]
                if hasattr(gaussian, '_opacity') and gaussian._opacity is not None:
                    gaussian._opacity = gaussian._opacity[mask_torch]
            except Exception as e:
                logger.warning(f"Error: {e}")

            # Clean up temporary files
            if os.path.exists(temp_ply):
                os.remove(temp_ply)
            if os.path.exists(refined_ply):
                os.remove(refined_ply)
            # Save ply to buffer
            buffer = io.BytesIO()
            gaussian.save_ply(buffer)
            buffer.seek(0)
            ply_bytes = buffer.getvalue()

            # Score confidence
            confidence = self.confidence_scorer.score_ply(ply_bytes)
            
            result = TrellisResult(ply_file=ply_bytes)

            logger.success(f"Trellis {model_name} finished generation in {generation_time:.2f}s (confidence: {confidence:.3f})")
            return result, confidence
            
        finally:
            if buffer:
                buffer.close()

