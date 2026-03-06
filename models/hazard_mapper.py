"""
Health Drift Engine - Hazard Mapper
Maps drift scores to risk probabilities using exponential hazard functions
"""

import numpy as np
from typing import Dict
from utils.constants import HAZARD_BETAS
from utils.logger import get_logger

logger = get_logger()


class HazardMapper:
    """Map domain drift scores to risk probabilities"""
    
    def __init__(self, beta_values: Dict[str, float] = None):
        """
        Initialize hazard mapper
        
        Args:
            beta_values: Domain-specific beta parameters (None = use defaults)
        """
        self.betas = beta_values if beta_values is not None else HAZARD_BETAS.copy()
        logger.info("Hazard mapper initialized", betas=self.betas)
    
    def compute_hazard_risk(
        self,
        drift_score: float,
        domain: str
    ) -> float:
        """
        Compute risk using exponential hazard transform
        
        Mathematical formulation:
            Risk = 1 - exp(-beta * drift)
        
        This ensures:
            - Risk ∈ [0, 1]
            - Risk = 0 when drift = 0
            - Risk → 1 as drift → ∞
            - Beta controls sensitivity
        
        Args:
            drift_score: Domain drift score (positive = worse)
            domain: Domain name ('Neuro', 'Cardio', 'Frailty')
            
        Returns:
            Risk probability [0, 1]
        """
        if domain not in self.betas:
            logger.warning(f"Domain {domain} not found, using default beta=5.0")
            beta = 5.0
        else:
            beta = self.betas[domain]
        
        # Ensure drift is non-negative (should be already, but safety check)
        drift_score = max(0, drift_score)
        
        # Exponential hazard transform
        risk = 1 - np.exp(-beta * drift_score)
        
        # Ensure [0, 1] bounds
        risk = np.clip(risk, 0.0, 1.0)
        
        return risk
    
    def compute_all_domain_risks(
        self,
        domain_drifts: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute risk for all domains
        
        Args:
            domain_drifts: Dictionary mapping domain -> drift score
            
        Returns:
            Dictionary mapping domain -> risk probability
        """
        risks = {}
        
        for domain, drift in domain_drifts.items():
            risks[domain] = self.compute_hazard_risk(drift, domain)
        
        logger.debug("Domain risks computed", risks=risks)
        
        return risks
    
    def inverse_hazard(
        self,
        risk: float,
        domain: str
    ) -> float:
        """
        Inverse transform: given risk, compute required drift
        
        Useful for understanding: "What drift would give this risk level?"
        
        Args:
            risk: Risk probability [0, 1]
            domain: Domain name
            
        Returns:
            Drift score required to achieve this risk
        """
        if domain not in self.betas:
            beta = 5.0
        else:
            beta = self.betas[domain]
        
        # Inverse of: risk = 1 - exp(-beta * drift)
        # => drift = -ln(1 - risk) / beta
        
        risk = np.clip(risk, 0.0, 0.9999)  # Avoid log(0)
        drift = -np.log(1 - risk) / beta
        
        return drift
    
    def calibrate_beta(
        self,
        observed_drifts: np.ndarray,
        observed_outcomes: np.ndarray,
        domain: str,
        target_auc: float = 0.85
    ) -> float:
        """
        Calibrate beta parameter to match observed data
        
        This would be used during training to optimize beta values
        
        Args:
            observed_drifts: Array of drift scores
            observed_outcomes: Binary outcomes (0=healthy, 1=declining)
            domain: Domain name
            target_auc: Target AUC-ROC
            
        Returns:
            Optimal beta value
        """
        from sklearn.metrics import roc_auc_score
        from scipy.optimize import minimize_scalar
        
        def objective(beta):
            # Compute predictions
            risks = 1 - np.exp(-beta * observed_drifts)
            
            # Compute AUC
            try:
                auc = roc_auc_score(observed_outcomes, risks)
                # Minimize distance from target AUC
                return abs(auc - target_auc)
            except:
                return 1.0  # Penalize invalid configurations
        
        # Optimize beta in range [1, 20]
        result = minimize_scalar(objective, bounds=(1, 20), method='bounded')
        
        optimal_beta = result.x
        
        logger.info(
            f"Calibrated beta for {domain}",
            optimal_beta=optimal_beta,
            original_beta=self.betas.get(domain, 5.0)
        )
        
        return optimal_beta
    
    def sensitivity_analysis(
        self,
        domain: str,
        drift_range: np.ndarray = None
    ) -> Dict[str, np.ndarray]:
        """
        Analyze sensitivity of risk to drift
        
        Args:
            domain: Domain name
            drift_range: Array of drift values to test (None = default range)
            
        Returns:
            Dictionary with drift values and corresponding risks
        """
        if drift_range is None:
            drift_range = np.linspace(0, 2, 100)
        
        risks = np.array([
            self.compute_hazard_risk(drift, domain)
            for drift in drift_range
        ])
        
        return {
            'drift': drift_range,
            'risk': risks,
            'beta': self.betas.get(domain, 5.0)
        }


if __name__ == "__main__":
    # Test hazard mapper
    mapper = HazardMapper()
    
    # Test single domain
    drift_neuro = 0.5
    risk_neuro = mapper.compute_hazard_risk(drift_neuro, 'Neuro')
    print(f"Neuro drift {drift_neuro} → risk {risk_neuro:.3f}")
    
    # Test all domains
    domain_drifts = {
        'Neuro': 0.4,
        'Cardio': 0.3,
        'Frailty': 0.2
    }
    risks = mapper.compute_all_domain_risks(domain_drifts)
    print("\nAll domain risks:")
    print(risks)
    
    # Sensitivity analysis
    sensitivity = mapper.sensitivity_analysis('Neuro')
    print(f"\nSensitivity analysis (sample):")
    print(f"Drift=0.5 → Risk={sensitivity['risk'][50]:.3f}")
