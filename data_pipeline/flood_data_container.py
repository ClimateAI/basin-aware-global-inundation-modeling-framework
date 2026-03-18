# flood_data_container.py

import numpy as np
import pandas as pd
import torch
import rasterio
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import logging
from dataclasses import dataclass
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class WatershedMetadata:
    """Metadata for a single watershed."""
    hybas_id: float
    latitude: float
    longitude: float
    lat_str: str
    lon_str: str
    is_initial: bool
    area_km2: float


class FloodDataContainer:
    """
    Unified container for all flood modeling data components.
    Supports multiple output formats for different ML algorithms.
    """
    
    def __init__(self, watershed_metadata: WatershedMetadata, base_path: str):
        """
        Initialize container for a single watershed.
        
        Parameters:
        -----------
        watershed_metadata : WatershedMetadata
            Metadata for the watershed
        base_path : str
            Base S3 or local path to training folder
        """
        self.metadata = watershed_metadata
        self.base_path = Path(base_path)
        
        # Spatial dimensions (will be set when loading raster)
        self.height: Optional[int] = None
        self.width: Optional[int] = None
        self.n_pixels: Optional[int] = None
        self.crs: Optional[str] = None
        self.transform: Optional[object] = None
        
        # Static features
        self.static_raster: Optional[np.ndarray] = None  # (H, W, C_static)
        self.static_bands: List[str] = []
        self.static_tabular: Optional[np.ndarray] = None  # (N_pixels, C_static)
        
        # Dynamic features
        self.dynamic_subwatershed: Optional[pd.DataFrame] = None
        self.dynamic_basin: Optional[pd.DataFrame] = None
        
        # Targets
        self.flood_masks_spatial: Optional[np.ndarray] = None  # (T, H, W)
        self.flood_masks_tabular: Optional[np.ndarray] = None  # (T, N_pixels)
        self.flood_dates: List[datetime] = []
        
        # Temporal alignment
        self.timestamps: List[datetime] = []
        self.valid_timesteps: Optional[np.ndarray] = None
        
        # Spatial metadata
        self.pixel_coords: Optional[np.ndarray] = None  # (N_pixels, 2) lat/lon
        self.pixel_valid_mask: Optional[np.ndarray] = None  # (N_pixels,)
        
        # Placeholder for graph structure (GNN)
        self.adjacency_matrix: Optional[torch.sparse.Tensor] = None
        self.edge_features: Optional[torch.Tensor] = None
        
        logger.info(f"Initialized FloodDataContainer for watershed {watershed_metadata.hybas_id}")
    
    def load_static_raster(self, raster_path: Optional[str] = None):
        """
        Load static raster features from multiband TIFF.
        Properly handles per-band NoData values as saved by extractRasterData.py
        """
        if raster_path is None:
            raster_path = (self.base_path / 'rasters' / 
                          f'multiband_subwatershed_Lon{self.metadata.lon_str}_'
                          f'Lat{self.metadata.lat_str}.tif')
        
        raster_path = str(raster_path)
        logger.info(f"Loading static raster from {raster_path}")
        
        # Handle S3 paths
        if raster_path.startswith('s3://'):
            vsi_path = '/vsis3/' + raster_path.replace('s3://', '')
            vsi_path = vsi_path.replace('//', '/')
            
            from rasterio.session import AWSSession
            with rasterio.Env(AWSSession(requester_pays=False)):
                src_path = vsi_path
        else:
            src_path = raster_path
        
        # Open and read with rasterio
        with rasterio.open(src_path) as src:
            self.height = src.height
            self.width = src.width
            self.n_pixels = self.height * self.width
            self.crs = src.crs
            self.transform = src.transform
            
            bands_data = []
            band_names = []
            
            # Get per-band NoData values
            nodata_values = src.nodatavals  # This is a tuple of NoData values, one per band
            
            for i in range(1, src.count + 1):
                # Read band data as float32 to handle NaN properly
                band_data = src.read(i).astype(np.float32)
                band_name = src.descriptions[i-1] if src.descriptions[i-1] else f'band_{i}'
                
                # Get the NoData value for THIS specific band
                band_nodata = nodata_values[i-1] if nodata_values else None
                
                # Convert NoData to NaN
                if band_nodata is not None:
                    # Handle both exact matches and close matches (for floating point)
                    if np.issubdtype(band_data.dtype, np.floating):
                        # For float data, use close comparison
                        band_data = np.where(np.isclose(band_data, band_nodata, rtol=1e-5), np.nan, band_data)
                    else:
                        # For integer data, use exact comparison
                        band_data = np.where(band_data == band_nodata, np.nan, band_data)
                
                # Additional cleanup for known NoData patterns from extractRasterData.py
                if 'elevation' in band_name.lower():
                    # Elevation uses -9999
                    band_data = np.where(band_data == -9999, np.nan, band_data)
                    # Also mask unrealistic elevations
                    band_data = np.where(band_data < -500, np.nan, band_data)
                    band_data = np.where(band_data > 9000, np.nan, band_data)
                elif any(soil in band_name.upper() for soil in ['CLAY', 'SAND', 'SILT']):
                    # Soil uses -32768
                    band_data = np.where(band_data == -32768, np.nan, band_data)
                    # Soil values should be 0-1000 g/kg
                    band_data = np.where((band_data < 0) | (band_data > 1000), np.nan, band_data)
                
                bands_data.append(band_data)
                band_names.append(band_name)
            
            # Stack all bands
            self.static_raster = np.stack(bands_data, axis=-1)
            self.static_bands = band_names
            
            # Create tabular version
            self.static_tabular = self.static_raster.reshape(-1, len(band_names))
            
            # Generate pixel coordinates
            self._generate_pixel_coordinates()
            
            # CRITICAL FIX: A pixel is valid if at least ONE band has valid data
            # (not all bands need to be valid - e.g., soil might be NoData over water)
            self.pixel_valid_mask = ~np.all(np.isnan(self.static_tabular), axis=1)
            
        logger.info(f"Loaded {len(self.static_bands)} static bands: {self.static_bands}")
        logger.info(f"Raster shape: {self.static_raster.shape}")
        logger.info(f"Valid pixels: {np.sum(self.pixel_valid_mask)}/{self.n_pixels}")
        
        # Debug if still no valid pixels
        if np.sum(self.pixel_valid_mask) == 0:
            logger.warning("No valid pixels found! Debugging band statistics:")
            for i, band_name in enumerate(self.static_bands):
                band_data = self.static_tabular[:, i]
                n_valid = np.sum(~np.isnan(band_data))
                unique_vals = np.unique(band_data[~np.isnan(band_data)])[:5]  # First 5 unique non-NaN values
                logger.warning(f"  Band {i} ({band_name}): {n_valid}/{self.n_pixels} valid, sample values: {unique_vals}")
   
    def _load_from_local_file(self, filepath):
        """Helper to load from local file with proper per-band NoData handling."""
        with rasterio.open(filepath) as src:
            self.height = src.height
            self.width = src.width
            self.n_pixels = self.height * self.width
            self.crs = src.crs
            self.transform = src.transform
            
            bands_data = []
            band_names = []
            
            # Get per-band NoData values
            nodata_values = src.nodatavals  # Tuple of NoData values
            
            for i in range(1, src.count + 1):
                band_data = src.read(i).astype(np.float32)
                band_name = src.descriptions[i-1] if src.descriptions[i-1] else f'band_{i}'
                
                # Use per-band NoData value
                band_nodata = nodata_values[i-1] if nodata_values else None
                
                if band_nodata is not None:
                    band_data = np.where(np.isclose(band_data, band_nodata, rtol=1e-5), np.nan, band_data)
                
                bands_data.append(band_data)
                band_names.append(band_name)
            
            self.static_raster = np.stack(bands_data, axis=-1)
            self.static_bands = band_names
            self.static_tabular = self.static_raster.reshape(-1, len(band_names))
            self._generate_pixel_coordinates()
            
            # Pixel is valid if at least ONE band has data
            self.pixel_valid_mask = ~np.all(np.isnan(self.static_tabular), axis=1)
            
    def load_dynamic_features(self, streamflow_path: Optional[str] = None):
        """
        Load dynamic climate, weather, and streamflow features from CSV files.
        Now uses Lat{latitude}_Lon{longitude} naming convention and loads all weather features.
        """
        if streamflow_path is None:
            streamflow_path = self.base_path / 'streamflowPredictions'
        else:
            # Ensure streamflow_path is a Path object
            streamflow_path = Path(streamflow_path)
        
        # UPDATED NAMING CONVENTION: Use Lat_Lon format instead of hybas_id
        # Load subwatershed predictions
        subwatershed_file = streamflow_path / f'subwatershed_predictions_Lat{self.metadata.lat_str}_Lon{self.metadata.lon_str}.csv'
        
        if subwatershed_file.exists():
            self.dynamic_subwatershed = pd.read_csv(subwatershed_file)
            
            # Ensure Date column exists and is datetime
            if 'Date' in self.dynamic_subwatershed.columns:
                self.dynamic_subwatershed['Date'] = pd.to_datetime(self.dynamic_subwatershed['Date'])
                self.dynamic_subwatershed.set_index('Date', inplace=True)
            elif 'date' in self.dynamic_subwatershed.columns:
                # Handle lowercase date column
                self.dynamic_subwatershed.rename(columns={'date': 'Date'}, inplace=True)
                self.dynamic_subwatershed['Date'] = pd.to_datetime(self.dynamic_subwatershed['Date'])
                self.dynamic_subwatershed.set_index('Date', inplace=True)
            
            # Log what columns were loaded (weather features + streamflow)
            weather_cols = [col for col in self.dynamic_subwatershed.columns if col != 'streamflow_pred']
            logger.info(f"Loaded subwatershed data: {self.dynamic_subwatershed.shape}")
            logger.info(f"  - Weather features: {weather_cols}")
            logger.info(f"  - Contains streamflow_pred: {'streamflow_pred' in self.dynamic_subwatershed.columns}")
        else:
            logger.warning(f"Subwatershed file not found: {subwatershed_file}")
        
        # UPDATED NAMING CONVENTION: Load river basin predictions
        basin_file = streamflow_path / f'river_basin_predictions_Lat{self.metadata.lat_str}_Lon{self.metadata.lon_str}.csv'
        
        if basin_file.exists():
            self.dynamic_basin = pd.read_csv(basin_file)
            
            # Ensure Date column exists and is datetime
            if 'Date' in self.dynamic_basin.columns:
                self.dynamic_basin['Date'] = pd.to_datetime(self.dynamic_basin['Date'])
                self.dynamic_basin.set_index('Date', inplace=True)
            elif 'date' in self.dynamic_basin.columns:
                # Handle lowercase date column
                self.dynamic_basin.rename(columns={'date': 'Date'}, inplace=True)
                self.dynamic_basin['Date'] = pd.to_datetime(self.dynamic_basin['Date'])
                self.dynamic_basin.set_index('Date', inplace=True)
            
            # Log what columns were loaded
            weather_cols = [col for col in self.dynamic_basin.columns if col != 'streamflow_pred']
            logger.info(f"Loaded river basin data: {self.dynamic_basin.shape}")
            logger.info(f"  - Weather features: {weather_cols}")
            logger.info(f"  - Contains streamflow_pred: {'streamflow_pred' in self.dynamic_basin.columns}")
        else:
            logger.warning(f"River basin file not found: {basin_file}")
    
    def get_dynamic_features_summary(self) -> Dict:
        """
        Get summary of all available dynamic features.
        
        Returns:
        --------
        Dict with feature information for both subwatershed and basin levels
        """
        summary = {}
        
        if self.dynamic_subwatershed is not None:
            summary['subwatershed'] = {
                'n_timesteps': len(self.dynamic_subwatershed),
                'weather_features': [col for col in self.dynamic_subwatershed.columns 
                                    if col not in ['streamflow_pred']],
                'has_streamflow': 'streamflow_pred' in self.dynamic_subwatershed.columns,
                'date_range': (self.dynamic_subwatershed.index.min(), 
                              self.dynamic_subwatershed.index.max()) if len(self.dynamic_subwatershed) > 0 else None
            }
        
        if self.dynamic_basin is not None:
            summary['river_basin'] = {
                'n_timesteps': len(self.dynamic_basin),
                'weather_features': [col for col in self.dynamic_basin.columns 
                                    if col not in ['streamflow_pred']],
                'has_streamflow': 'streamflow_pred' in self.dynamic_basin.columns,
                'date_range': (self.dynamic_basin.index.min(), 
                              self.dynamic_basin.index.max()) if len(self.dynamic_basin) > 0 else None
            }
        
        return summary

   
    def load_flood_targets(self, flood_path: Optional[str] = None):
        """
        Load and process OPERA DSWx flood maps.
        Convert to binary classification: water (1,2,3) vs not_water (0).
        """
        if flood_path is None:
            flood_file = (self.base_path / 'floodMaps' / 
                         f'dswx_s1_timeseries_subwatershed_Lon{self.metadata.lon_str}_'
                         f'Lat{self.metadata.lat_str}.tif')
        else:
            flood_file = Path(flood_path)
        
        if not flood_file.exists():
            logger.warning(f"Flood map file not found: {flood_file}")
            # Initialize with empty arrays so feature processor doesn't fail
            self.flood_masks_spatial = np.array([])
            self.flood_masks_tabular = np.array([])
            self.flood_dates = []
            self.valid_timesteps = np.array([])
            return
        
        logger.info(f"Loading flood targets from {flood_file}")
        
        with rasterio.open(str(flood_file)) as src:
            flood_masks = []
            flood_dates = []
            
            for i in range(1, src.count + 1):
                band_data = src.read(i)
                band_desc = src.descriptions[i-1] if src.descriptions[i-1] else f'band_{i}'
                
                # Extract date from band description (format: DSWx_S1_YYYY-MM-DD)
                try:
                    date_str = band_desc.split('_')[-1]
                    flood_date = pd.to_datetime(date_str)
                    flood_dates.append(flood_date)
                except:
                    flood_dates.append(None)
                
                # Convert to binary classification
                # Water classes: 1, 2, 3
                # Not water: 0
                # NoData: 255 -> -1 (will be masked)
                
                binary_mask = np.full_like(band_data, -1, dtype=np.float32)
                binary_mask[np.isin(band_data, [1, 2, 3])] = 1.0  # Water
                binary_mask[band_data == 0] = 0.0  # Not water
                
                flood_masks.append(binary_mask)
            
            # Stack temporal dimension (T, H, W)
            self.flood_masks_spatial = np.stack(flood_masks, axis=0)
            self.flood_dates = flood_dates
            
            # Create flattened version (T, N_pixels)
            self.flood_masks_tabular = self.flood_masks_spatial.reshape(
                len(flood_masks), -1
            )
            
            # Create valid timesteps mask (timesteps with at least some valid data)
            self.valid_timesteps = np.any(
                self.flood_masks_tabular != -1, axis=1
            )
            
            logger.info(f"Loaded {len(flood_masks)} flood masks")
            logger.info(f"Valid timesteps: {np.sum(self.valid_timesteps)}/{len(flood_masks)}")
    
    def _generate_pixel_coordinates(self):
        """Generate lat/lon coordinates for each pixel."""
        rows, cols = np.meshgrid(range(self.height), range(self.width), indexing='ij')
        
        # Convert pixel indices to coordinates using transform
        xs, ys = rasterio.transform.xy(
            self.transform, rows.flatten(), cols.flatten()
        )
        
        self.pixel_coords = np.column_stack([xs, ys])
    
    def get_aligned_features_for_date(self, target_date: datetime, 
                                     lag_days: int = 3) -> Dict:
        """
        Get aligned features for a specific flood observation date.
        Includes all weather features and streamflow predictions.
        
        Parameters:
        -----------
        target_date : datetime
            Date of flood observation
        lag_days : int
            Number of days to look back for dynamic features
            
        Returns:
        --------
        Dict with aligned features including weather and streamflow data
        """
        aligned_data = {
            'static': self.static_tabular,
            'target_date': target_date
        }
        
        # Get dynamic features with lag
        if self.dynamic_subwatershed is not None:
            date_range = pd.date_range(
                end=target_date, periods=lag_days + 1, freq='D'
            )
            
            # Extract features for date range
            try:
                # Get all columns (weather + streamflow) for the date range
                subwatershed_features = self.dynamic_subwatershed.loc[date_range]
                
                # Also get basin features if available
                basin_features = None
                if self.dynamic_basin is not None:
                    basin_features = self.dynamic_basin.loc[date_range]
                
                aligned_data['dynamic_subwatershed'] = subwatershed_features
                aligned_data['dynamic_basin'] = basin_features
                
                # Add summary of what features are included
                aligned_data['feature_summary'] = {
                    'subwatershed_features': list(subwatershed_features.columns),
                    'basin_features': list(basin_features.columns) if basin_features is not None else [],
                    'n_days': len(date_range)
                }
                
            except KeyError as e:
                logger.warning(f"Missing dynamic data for {target_date}: {e}")
                # Try to get partial data if some dates are missing
                available_dates = []
                for date in date_range:
                    if date in self.dynamic_subwatershed.index:
                        available_dates.append(date)
                
                if available_dates:
                    logger.info(f"Found {len(available_dates)}/{len(date_range)} dates")
                    aligned_data['dynamic_subwatershed'] = self.dynamic_subwatershed.loc[available_dates]
                    if self.dynamic_basin is not None:
                        aligned_data['dynamic_basin'] = self.dynamic_basin.loc[available_dates]
                else:
                    aligned_data['dynamic_subwatershed'] = None
                    aligned_data['dynamic_basin'] = None
        
        return aligned_data
