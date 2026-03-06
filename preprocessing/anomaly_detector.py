"""
Health Drift Engine - Anomaly Detector
Statistical anomaly detection based on z-scores and acceleration
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from utils.logger import get_logger
from utils.constants import ANOMALY_ZSCORE_THRESHOLD, ANOMALY_ACCELERATION_MULTIPLIER

logger = get_logger()


class AnomalyDetector:
    """Detect statistical anomalies in time series data"""
    
    def __init__(
        self,
        zscore_threshold: float = ANOMALY_ZSCORE_THRESHOLD,
        acceleration_multiplier: float = ANOMALY_ACCELERATION_MULTIPLIER
    ):
        self.zscore_threshold = zscore_threshold
        self.acceleration_multiplier = acceleration_multiplier
    
    def detect_zscore_anomalies(
        self,
        df: pd.DataFrame,
        feature: str,
        age: int,
        sex: str
    ) -> pd.DataFrame:
        """
        Detect anomalies based on z-score threshold
        
        Args:
            df: DataFrame with normalized features
            feature: Feature name
            age: User age (for context)
            sex: User sex (for context)
            
        Returns:
            DataFrame with anomaly flag column
        """
        result_df = df.copy()
        
        # Z-score should already be computed (normalized feature)
        if feature not in result_df.columns:
            logger.warning(f"Feature {feature} not found in DataFrame")
            return result_df
        
        # Flag anomalies where |z-score| > threshold
        anomaly_column = f'{feature}_zscore_anomaly'
        result_df[anomaly_column] = np.abs(result_df[feature]) > self.zscore_threshold
        
        return result_df
    
    def detect_acceleration_anomalies(
        self,
        df: pd.DataFrame,
        feature: str,
        expected_slope: float
    ) -> pd.DataFrame:
        """
        Detect anomalies based on excessive acceleration
        
        Args:
            df: DataFrame with acceleration columns
            feature: Feature name
            expected_slope: Expected annual slope from demographics
            
        Returns:
            DataFrame with acceleration anomaly flag
        """
        result_df = df.copy()
        
        acceleration_col = f'{feature}_acceleration'
        
        if acceleration_col not in result_df.columns:
            logger.warning(f"Acceleration column {acceleration_col} not found")
            return result_df
        
        # Anomaly if acceleration > multiplier * expected slope
        # (in absolute terms, adjusted for direction)
        threshold = abs(expected_slope) * self.acceleration_multiplier
        
        anomaly_column = f'{feature}_accel_anomaly'
        result_df[anomaly_column] = (
            np.abs(result_df[acceleration_col]) > threshold
        )
        
        return result_df
    
    def detect_all_anomalies(
        self,
        df: pd.DataFrame,
        features: List[str],
        age: int,
        sex: str,
        expected_slopes: Dict[str, float]
    ) -> pd.DataFrame:
        """
        Detect all types of anomalies for all features
        
        Args:
            df: DataFrame with normalized features and slopes
            features: List of features to check
            age: User age
            sex: User sex
            expected_slopes: Dict mapping feature -> expected slope
            
        Returns:
            DataFrame with anomaly flags
        """
        logger.info("Detecting anomalies", features=len(features))
        
        result_df = df.copy()
        
        for feature in features:
            if feature in df.columns:
                # Z-score anomalies
                result_df = self.detect_zscore_anomalies(
                    result_df, feature, age, sex
                )
                
                # Acceleration anomalies
                if feature in expected_slopes:
                    result_df = self.detect_acceleration_anomalies(
                        result_df, feature, expected_slopes[feature]
                    )
        
        logger.info("Anomaly detection complete")
        
        return result_df
    
    def summarize_anomalies(
        self,
        df: pd.DataFrame,
        date: pd.Timestamp = None
    ) -> List[Dict[str, Any]]:
        """
        Create structured anomaly summary for a specific date
        
        Args:
            df: DataFrame with anomaly flags
            date: Specific date to summarize (None = most recent)
            
        Returns:
            List of anomaly dictionaries
        """
        if date is None:
            # Use most recent date
            if 'timestamp' in df.columns:
                date = df['timestamp'].max()
            else:
                date = df.index.max()
        
        # Filter to specific date
        if 'timestamp' in df.columns:
            row = df[df['timestamp'] == date]
        else:
            row = df[df.index == date]
        
        if row.empty:
            return []
        
        row = row.iloc[0]
        
        anomalies = []
        
        # Find all anomaly columns
        anomaly_cols = [col for col in df.columns if 'anomaly' in col]
        
        for col in anomaly_cols:
            if row[col]:
                # Parse feature name from column
                if '_zscore_anomaly' in col:
                    feature = col.replace('_zscore_anomaly', '')
                    anomaly_type = 'Z-score'
                    value = row.get(feature, np.nan)
                elif '_accel_anomaly' in col:
                    feature = col.replace('_accel_anomaly', '')
                    anomaly_type = 'Acceleration'
                    value = row.get(f'{feature}_acceleration', np.nan)
                else:
                    continue
                
                anomalies.append({
                    'feature': feature,
                    'type': anomaly_type,
                    'value': float(value) if not np.isnan(value) else None,
                    'timestamp': str(date),
                    'severity': self._classify_severity(value, anomaly_type)
                })
        
        return anomalies
    
    def _classify_severity(self, value: float, anomaly_type: str) -> str:
        """Classify anomaly severity"""
        if np.isnan(value):
            return 'Unknown'
        
        abs_value = abs(value)
        
        if anomaly_type == 'Z-score':
            if abs_value > 4:
                return 'Critical'
            elif abs_value > 3:
                return 'High'
            else:
                return 'Moderate'
        else:  # Acceleration
            if abs_value > 10:
                return 'Critical'
            elif abs_value > 5:
                return 'High'
            else:
                return 'Moderate'


if __name__ == "__main__":
    # Test anomaly detector
    dates = pd.date_range('2024-01-01', periods=100)
    
    # Normal data with a few anomalies
    values = np.random.normal(0, 1, 100)
    values[50] = 3.5  # Z-score anomaly
    values[75] = -4.0  # Another anomaly
    
    df = pd.DataFrame({
        'timestamp': dates,
        'test_feature': values,
        'test_feature_acceleration': np.random.normal(0, 0.1, 100)
    })
    df.loc[50, 'test_feature_acceleration'] = 2.0  # Acceleration anomaly
    
    detector = AnomalyDetector()
    result = detector.detect_zscore_anomalies(df, 'test_feature', 55, 'male')
    
    print("Anomalies detected:")
    print(result[result['test_feature_zscore_anomaly']][['timestamp', 'test_feature']])
