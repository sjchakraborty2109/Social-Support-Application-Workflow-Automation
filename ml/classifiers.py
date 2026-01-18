"""ML Eligibility Scoring"""

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
from pathlib import Path
from utils.logging_config import get_logger

logger = get_logger(__name__)


# Data structures

@dataclass
class EligibilityResult:
    """Result from eligibility scoring."""
    applicant_id: str
    probability_eligible: float
    decision: str  # "APPROVE", "MANUAL_REVIEW", "SOFT_DECLINE"
    rationale: str
    feature_importance: Dict[str, float]
    risk_factors: List[str]
    support_factors: List[str]


# FEATURE ENGINEERING - The Most Critical ML Step

class FeatureEngineer:
   
    POVERTY_LINE_AED = 2500.0  # UAE poverty line (monthly)
    MIN_INCOME_THRESHOLD = 1000.0
    TYPICAL_INCOME = 8000.0
    
    EMPLOYMENT_MAP = {
        "unemployed": 0.0,
        "retired": 0.3,
        "self_employed": 0.6,
        "employed": 1.0,  # best case
    }
    
    HOUSING_MAP = {
        "no_shelter": 0.0,
        "subsidized": 0.4,
        "rented": 0.6,
        "owned": 1.0,
    }
    
    EDUCATION_MAP = {
        "none": 0.0,
        "primary": 0.2,
        "secondary": 0.4,
        "diploma": 0.6,
        "bachelor": 0.8,
        "master": 0.9,
        "phd": 1.0,
    }
    
    MARITAL_MAP = {
        "single": 0.25,
        "married": 0.75,
        "divorced": 0.5,
        "widowed": 0.5,
    }
    
    def engineer_features(self, applicant: Dict[str, Any]) -> Dict[str, float]:

        features = {}
        
        features["monthly_income"] = float(applicant.get("monthly_income") or applicant.get("current_income") or 0.0)
        features["family_size"] = int(applicant.get("family_size", 1))
        features["age"] = int(applicant.get("age", 30))
        features["credit_score"] = int(applicant.get("credit_score", 650))
        features["employment_history_years"] = float(applicant.get("employment_history_years", 0.0))
        features["outstanding_debt"] = float(applicant.get("outstanding_debt", 0.0))
        features["monthly_rent"] = float(applicant.get("monthly_rent", 0.0))
        features["dependents_count"] = int(applicant.get("dependents_count") or applicant.get("dependents", 0))
        
        features["has_bank_account"] = 1.0 if applicant.get("has_bank_account") else 0.0
        features["has_technical_skills"] = 1.0 if applicant.get("has_technical_skills") else 0.0
        features["is_uae_national"] = 1.0 if applicant.get("nationality", "").upper() == "UAE" else 0.0
        
        employment_status = applicant.get("employment_status", "employed").lower()
        features["employment_status_encoded"] = self.EMPLOYMENT_MAP.get(employment_status, 0.5)
        
        housing_status = applicant.get("housing_status", "rented").lower()
        features["housing_status_encoded"] = self.HOUSING_MAP.get(housing_status, 0.5)
        
        education_level = applicant.get("education_level", "secondary").lower()
        features["education_level_encoded"] = self.EDUCATION_MAP.get(education_level, 0.4)
        
        marital_status = applicant.get("marital_status", "single").lower()
        features["marital_status_encoded"] = self.MARITAL_MAP.get(marital_status, 0.5)
        
        features["income_poverty_ratio"] = features["monthly_income"] / self.POVERTY_LINE_AED
        
        features["income_per_family_member"] = (
            features["monthly_income"] / features["family_size"]
            if features["family_size"] > 0 else 0.0
        )
        
        features["rent_to_income_ratio"] = (
            features["monthly_rent"] / features["monthly_income"]
            if features["monthly_income"] > 0 else 0.0
        )
        
        features["debt_to_income_ratio"] = (
            features["outstanding_debt"] / (features["monthly_income"] * 12)
            if features["monthly_income"] > 0 else 0.0
        )
        
        features["credit_score_normalized"] = (features["credit_score"] - 300) / (850 - 300)
        
        features["dependency_ratio"] = (
            features["dependents_count"] / features["family_size"]
            if features["family_size"] > 0 else 0.0
        )
        

        features["economic_vulnerability"] = (
            (1.0 - features["employment_status_encoded"]) * 0.4 +
            (1.0 - features["income_poverty_ratio"]) * 0.3 +
            features["rent_to_income_ratio"] * 0.2 +
            (1.0 - features["housing_status_encoded"]) * 0.1
        )
        

        features["employment_stability"] = (
            features["employment_status_encoded"] * 0.6 +
            min(features["employment_history_years"] / 10.0, 1.0) * 0.4
        )
        
        features["family_support_need"] = (
            features["family_size"] / 10.0 +  # Normalized
            features["dependency_ratio"]
        ) / 2.0
        
        age_factor = 1.0
        if features["age"] < 25:
            age_factor = features["age"] / 25.0  # young, less experience
        elif features["age"] > 55:
            age_factor = max(0.3, 1.0 - (features["age"] - 55) / 30.0)  # older, harder to find work
        features["employability_score"] = (
            age_factor * features["education_level_encoded"] *
            (1.0 + features["has_technical_skills"] * 0.5)
        )
        
        # ===== DATA QUALITY FEATURE =====
        features["data_quality_score"] = float(applicant.get("data_quality_score", 0.9))
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Return list of all feature names (for consistency)."""
        return [
            # Raw features
            "monthly_income", "family_size", "age", "credit_score",
            "employment_history_years", "outstanding_debt", "monthly_rent",
            "dependents_count", "has_bank_account", "has_technical_skills",
            "is_uae_national",
            # Categorical encodings
            "employment_status_encoded", "housing_status_encoded",
            "education_level_encoded", "marital_status_encoded",
            # Derived ratios
            "income_poverty_ratio", "income_per_family_member",
            "rent_to_income_ratio", "debt_to_income_ratio",
            "credit_score_normalized", "dependency_ratio",
            # Interactions
            "economic_vulnerability", "employment_stability",
            "family_support_need", "employability_score",
            # Quality
            "data_quality_score"
        ]


# ML CLASSIFIER - RandomForest Model

class EligibilityClassifier:
    """
    ML classifier for eligibility prediction.
    
    MODEL CHOICE: RandomForestClassifier
    - Ensemble of decision trees (typically 100 trees)
    - Each tree votes, majority wins
    - Robust, interpretable, no scaling needed
    
    ALTERNATIVES CONSIDERED:
    - Logistic Regression: Too simple, linear relationships only
    - XGBoost: More powerful but needs tuning, less interpretable
    - Neural Networks: Overkill for tabular data, need more data
    
    DECISION THRESHOLDS:
    - >= 0.70: AUTO APPROVE (high confidence)
    - 0.40-0.70: MANUAL REVIEW (borderline cases)
    - < 0.40: SOFT DECLINE (low probability)
    """
    
    def __init__(
        self,
        approval_threshold: float = 0.70,
        review_threshold: float = 0.40
    ):
        """
        Initialize classifier.
        
        Args:
            approval_threshold: Probability threshold for auto-approval
            review_threshold: Minimum probability for manual review
        """
        self.feature_engineer = FeatureEngineer()
        self.model: Optional[RandomForestClassifier] = None
        self.feature_names: List[str] = []
        self.approval_threshold = approval_threshold
        self.review_threshold = review_threshold
        self.is_trained = False
    
    def train(
        self,
        training_data: List[Dict[str, Any]],
        labels: List[int],
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train the RandomForest model.
        
        Args:
            training_data: List of applicant dictionaries
            labels: List of 0 (reject) or 1 (approve) labels
            save_path: Optional path to save trained model
        
        Returns:
            Training metrics dictionary
        """
        logger.info(f"🎓 Training model on {len(training_data)} samples...")
        
        # Engineer features for all training data
        X = []
        for applicant in training_data:
            features = self.feature_engineer.engineer_features(applicant)
            X.append([features[f] for f in self.feature_engineer.get_feature_names()])
        
        X = np.array(X)
        y = np.array(labels)
        self.feature_names = self.feature_engineer.get_feature_names()
        
        # Split train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train RandomForest
        self.model = RandomForestClassifier(
            n_estimators=100,  # 100 trees
            max_depth=10,  # Prevent overfitting
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",  # Handle class imbalance
            n_jobs=-1  # Use all CPU cores
        )
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "accuracy": self.model.score(X_test, y_test),
            "roc_auc": roc_auc_score(y_test, y_pred_proba),
            "classification_report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "feature_importance": dict(zip(self.feature_names, self.model.feature_importances_))
        }
        
        logger.info(f"Model trained. Accuracy: {metrics['accuracy']:.2%}, AUC: {metrics['roc_auc']:.2%}")
        
        # Save model
        if save_path:
            self.save_model(save_path)
        
        return metrics
    
    def predict(self, applicant: Dict[str, Any]) -> EligibilityResult:
        """
        Predict eligibility for a single applicant.
        
        Args:
            applicant: Applicant data dictionary
        
        Returns:
            EligibilityResult with probability, decision, rationale
        """
        if not self.is_trained:
            # Fallback to rule-based if model not trained
            return self._rule_based_scoring(applicant)
        
        # Engineer features
        features = self.feature_engineer.engineer_features(applicant)
        X = np.array([[features[f] for f in self.feature_names]])
        
        # Predict probability
        probability = self.model.predict_proba(X)[0, 1]
        probability = float(probability)  # Convert numpy.float64 to Python float
        
        # Make decision based on thresholds
        if probability >= self.approval_threshold:
            decision = "APPROVE"
        elif probability >= self.review_threshold:
            decision = "MANUAL_REVIEW"
        else:
            decision = "SOFT_DECLINE"
        
        # Get feature importance for this prediction
        feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
        # Convert numpy floats to Python floats for serialization
        feature_importance = {k: float(v) for k, v in feature_importance.items()}
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        # Generate explanation
        rationale = self._generate_rationale(applicant, features, probability, decision)
        risk_factors, support_factors = self._identify_factors(features, feature_importance)
        
        result = EligibilityResult(
            applicant_id=applicant.get("applicant_id", "unknown"),
            probability_eligible=probability,
            decision=decision,
            rationale=rationale,
            feature_importance=feature_importance,
            risk_factors=risk_factors,
            support_factors=support_factors
        )
        
        logger.info(f"Prediction: {decision} (p={probability:.2%})")
        
        return result
    
    def _rule_based_scoring(self, applicant: Dict[str, Any]) -> EligibilityResult:
        """
        Fallback rule-based scoring when ML model isn't trained.
        
        Simple heuristic using domain knowledge.
        """
        features = self.feature_engineer.engineer_features(applicant)
        
        # Calculate score based on rules
        score = 0.5  # Start neutral
        
        # Income factors
        if features["income_poverty_ratio"] < 0.8:
            score += 0.20
        elif features["income_poverty_ratio"] > 1.5:
            score -= 0.15
        
        # Family factors
        if features["family_size"] >= 5:
            score += 0.10
        if features["income_per_family_member"] < 600:
            score += 0.15
        
        # Employment factors
        if features["employment_status_encoded"] == 0.0:  # Unemployed
            score += 0.15
        elif features["employment_status_encoded"] == 1.0:  # Employed
            score -= 0.10
        
        # Housing factors
        if features["rent_to_income_ratio"] > 0.6:
            score += 0.10
        
        # Credit factors
        if features["credit_score_normalized"] < 0.5:
            score += 0.05
        
        # Cap score between 0 and 1
        probability = max(0.0, min(1.0, score))
        
        # Decision
        if probability >= self.approval_threshold:
            decision = "APPROVE"
        elif probability >= self.review_threshold:
            decision = "MANUAL_REVIEW"
        else:
            decision = "SOFT_DECLINE"
        
        # Feature importance (mock for rule-based)
        feature_importance = {
            "income_poverty_ratio": 0.25,
            "family_size": 0.20,
            "employment_status_encoded": 0.15,
            "income_per_family_member": 0.15,
            "rent_to_income_ratio": 0.10,
            "credit_score_normalized": 0.05
        }
        
        rationale = self._generate_rationale(applicant, features, probability, decision)
        risk_factors, support_factors = self._identify_factors(features, feature_importance)
        
        return EligibilityResult(
            applicant_id=applicant.get("applicant_id", "unknown"),
            probability_eligible=probability,
            decision=decision,
            rationale=rationale,
            feature_importance=feature_importance,
            risk_factors=risk_factors,
            support_factors=support_factors
        )
    
    def _generate_rationale(
        self,
        applicant: Dict[str, Any],
        features: Dict[str, float],
        probability: float,
        decision: str
    ) -> str:
        """Generate human-readable explanation."""
        name = applicant.get("applicant_name") or applicant.get("name_english") or "Applicant"
        income = features["monthly_income"]
        family_size = features["family_size"]
        income_per_person = features["income_per_family_member"]
        
        if decision == "APPROVE":
            return (
                f"{name} is APPROVED for support. "
                f"Family of {int(family_size)} with {income:.0f} AED/month income "
                f"({income_per_person:.0f} AED per person) qualifies for assistance. "
                f"ML confidence: {probability:.1%}."
            )
        elif decision == "MANUAL_REVIEW":
            return (
                f"{name} requires MANUAL REVIEW. "
                f"Borderline case with {income:.0f} AED/month for family of {int(family_size)}. "
                f"ML confidence: {probability:.1%}. Human assessment recommended."
            )
        else:
            return (
                f"{name} receives SOFT DECLINE. "
                f"Current income ({income:.0f} AED/month) and circumstances suggest "
                f"alternative support programs may be more appropriate. "
                f"ML confidence: {probability:.1%}. Applicant may reapply."
            )
    
    def _identify_factors(
        self,
        features: Dict[str, float],
        feature_importance: Dict[str, float]
    ) -> Tuple[List[str], List[str]]:
        """Identify risk and support factors."""
        risk_factors = []
        support_factors = []
        
        # Analyze top features
        if features.get("economic_vulnerability", 0) > 0.6:
            risk_factors.append("High economic vulnerability")
        
        if features.get("income_poverty_ratio", 0) < 0.8:
            support_factors.append("Income below poverty threshold")
        
        if features.get("family_size", 0) >= 5:
            support_factors.append("Large family size")
        
        if features.get("employment_status_encoded", 0) == 0.0:
            support_factors.append("Currently unemployed")
        
        if features.get("rent_to_income_ratio", 0) > 0.6:
            risk_factors.append("High housing cost burden")
        
        if features.get("debt_to_income_ratio", 0) > 0.5:
            risk_factors.append("Significant debt burden")
        
        if features.get("has_technical_skills", 0) == 1.0:
            support_factors.append("Has technical skills for retraining")
        
        return risk_factors, support_factors
    
    def save_model(self, filepath: str):
        """Save trained model to disk."""
        model_data = {
            "model": self.model,
            "feature_names": self.feature_names,
            "thresholds": {
                "approval": self.approval_threshold,
                "review": self.review_threshold
            }
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)
        
        logger.info(f"💾 Model saved to: {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from disk."""
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)
        
        self.model = model_data["model"]
        self.feature_names = model_data["feature_names"]
        self.approval_threshold = model_data["thresholds"]["approval"]
        self.review_threshold = model_data["thresholds"]["review"]
        self.is_trained = True
        
        logger.info(f"📂 Model loaded from: {filepath}")


# GLOBAL CLASSIFIER INSTANCE

classifier = EligibilityClassifier()

# Auto-load trained model if it exists
try:
    import joblib
    from pathlib import Path
    model_path = Path(__file__).parent.parent / "models" / "eligibility_model.pkl"
    if model_path.exists():
        classifier.model = joblib.load(model_path)
        classifier.is_trained = True
        classifier.feature_names = classifier.feature_engineer.get_feature_names()
        logger.info(f"Loaded trained model from {model_path}")
    else:
        logger.warning(f"No trained model found at {model_path}. Using rule-based scoring.")
        # Also need to set feature names
        if hasattr(classifier.model, 'n_features_in_'):
            classifier.feature_names = classifier.feature_engineer.get_feature_names()
        print(f"Loaded trained model from {model_path}")
except Exception as e:
    print(f"Model will use fallback logic: {e}")


if __name__ == "__main__":
    """Demo: Train and test the classifier."""
    print("🧪 Testing ML Classifier\n")
    
    # Generate synthetic training data
    from utils.synthetic_data import SyntheticDataGenerator, asdict
    
    generator = SyntheticDataGenerator(seed=42)
    
    # Generate 200 training samples
    applicants = generator.generate_batch(count=200)
    training_data = [asdict(a) for a in applicants]
    
    # Create labels based on simple rules (for demo)
    labels = []
    for applicant in applicants:
        income_per_person = applicant.monthly_income / applicant.family_size
        # Eligible if: low income per person OR unemployed with family
        eligible = (
            income_per_person < 800 or
            (applicant.employment_status == "unemployed" and applicant.family_size >= 3)
        )
        labels.append(1 if eligible else 0)
    
    print(f"Training data: {len(training_data)} samples")
    print(f"Eligible: {sum(labels)} ({sum(labels)/len(labels):.1%})")
    
    # Train model
    clf = EligibilityClassifier()
    metrics = clf.train(training_data, labels)
    
    print(f"\nModel Performance:")
    print(f"   Accuracy: {metrics['accuracy']:.2%}")
    print(f"   ROC-AUC: {metrics['roc_auc']:.2%}")
    
    print(f"\nTop Features:")
    top_features = sorted(
        metrics["feature_importance"].items(),
        key=lambda x: x[1],
        reverse=True
    )[:5]
    for feat, importance in top_features:
        print(f"   {feat}: {importance:.3f}")
    
    # Test prediction
    test_applicant = asdict(applicants[0])
    result = clf.predict(test_applicant)
    
    print(f"\nTest Prediction:")
    print(f"   Decision: {result.decision}")
    print(f"   Probability: {result.probability_eligible:.2%}")
    print(f"   Rationale: {result.rationale}")
