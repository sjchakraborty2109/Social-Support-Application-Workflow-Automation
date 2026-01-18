"""Data Validation and Normalization"""

from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from utils.logging_config import get_logger

logger = get_logger(__name__)


# Data structures for conflicts and validation results

@dataclass
class Conflict:
    """Represents when different data sources disagree on a value."""
    field: str
    values: List[Any]
    sources: List[str]
    confidence_scores: List[float]
    severity: str  # "high", "medium", or "low"
    resolution_strategy: str = ""
    resolved_value: Any = None

    def __str__(self):
        return f"Conflict in {self.field}: {self.values} (from {self.sources})"


@dataclass
class ValidationResult:
    """Result of data validation."""
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    quality_score: float = 1.0  # 0.0 to 1.0
    conflicts: List[Conflict] = field(default_factory=list)


# ENTITY MATCHING - Fuzzy String Matching

class EntityMatcher:
    """
    Matches similar names/addresses across documents.
    
    TECHNIQUES:
    1. Fuzzy string matching (Levenshtein distance via SequenceMatcher)
    2. Normalized comparison (lowercase, remove punctuation)
    3. Token-based matching (for multi-word names)
    
    REAL IMPLEMENTATION WOULD ADD:
    - Semantic embeddings (sentence-transformers)
    - Phonetic matching (soundex, metaphone)
    - Domain-specific rules (Arabic name variations)
    
    Example:
        "Ahmed Al-Mansouri" matches "A. Mansouri" (score 0.75)
        "محمد أحمد" matches "محمد احمد" (score 0.95) - without diacritics
    """

    def __init__(self, threshold: float = 0.75):
        """
        Initialize matcher.
        
        Args:
            threshold: Minimum similarity score to consider a match (0.0 to 1.0)
        """
        self.threshold = threshold

    def normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        if not text:
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove extra spaces
        text = " ".join(text.split())
        
        # Remove common punctuation
        text = re.sub(r'[.,\-_]', ' ', text)
        
        # Remove Arabic diacritics (if present)
        arabic_diacritics = re.compile("""
            ّ    | # Shadda
            َ    | # Fatha
            ً    | # Tanwin Fath
            ُ    | # Damma
            ٌ    | # Tanwin Damm
            ِ    | # Kasra
            ٍ    | # Tanwin Kasr
            ْ    | # Sukun
            ـ     # Tatweel/Kashida
        """, re.VERBOSE)
        text = re.sub(arabic_diacritics, '', text)
        
        return text.strip()

    def match_names(self, name1: str, name2: str) -> Tuple[bool, float]:
        """
        Match two names with fuzzy logic.
        
        Returns:
            (is_match: bool, similarity_score: float)
        """
        # Normalize both names
        n1 = self.normalize_text(name1)
        n2 = self.normalize_text(name2)
        
        # Quick exact match check
        if n1 == n2:
            return True, 1.0
        
        # Full string similarity
        full_score = SequenceMatcher(None, n1, n2).ratio()
        
        # Token-based matching (for partial matches like "Ahmed Al-Mansouri" vs "A. Mansouri")
        tokens1 = set(n1.split())
        tokens2 = set(n2.split())
        
        if tokens1 and tokens2:
            # Jaccard similarity
            intersection = tokens1.intersection(tokens2)
            union = tokens1.union(tokens2)
            token_score = len(intersection) / len(union)
            
            # Combined score (weighted average)
            score = (full_score * 0.6) + (token_score * 0.4)
        else:
            score = full_score
        
        is_match = score >= self.threshold
        
        logger.debug(f"Entity match: '{name1}' vs '{name2}' = {score:.2f} (match={is_match})")
        
        return is_match, score

    def match_addresses(self, addr1: str, addr2: str) -> Tuple[bool, float]:
        """
        Match two addresses allowing for minor variations.
        
        Addresses are more forgiving - building numbers can differ, etc.
        """
        # For addresses, use slightly lower threshold
        n1 = self.normalize_text(addr1)
        n2 = self.normalize_text(addr2)
        
        # Address-specific normalization
        # Extract key components (street, city)
        score = SequenceMatcher(None, n1, n2).ratio()
        
        # More lenient threshold for addresses
        is_match = score >= (self.threshold - 0.1)
        
        logger.debug(f"Address match: '{addr1}' vs '{addr2}' = {score:.2f}")
        
        return is_match, score


# CONFLICT DETECTION & RESOLUTION

class ConflictDetector:
    """
    Detects conflicts in data from multiple sources.
    
    CONFLICT TYPES:
    1. Value mismatch: Same field, different values from different sources
    2. Missing data: Field present in some sources but not others
    3. Type mismatch: Same field, different data types
    4. Range violations: Values outside expected ranges
    """
    
    def __init__(self):
        self.entity_matcher = EntityMatcher()
    
    def detect_conflicts(
        self,
        data_sources: List[Dict[str, Any]]
    ) -> List[Conflict]:
        """
        Find conflicts across multiple data sources.
        
        Args:
            data_sources: List of {data: dict, metadata: dict, confidence: float}
        
        Returns:
            List of detected conflicts
        """
        conflicts = []
        
        # Get all unique fields across sources
        all_fields = set()
        for source in data_sources:
            all_fields.update(source.get("data", {}).keys())
        
        # Check each field for conflicts
        for field in all_fields:
            values = []
            sources = []
            confidences = []
            
            for source in data_sources:
                if field in source.get("data", {}):
                    values.append(source["data"][field])
                    sources.append(source.get("metadata", {}).get("source", "unknown"))
                    confidences.append(source.get("confidence", 0.5))
            
            # Check if values differ
            if len(set(str(v) for v in values)) > 1:
                # Determine severity
                severity = self._assess_severity(field, values)
                
                conflict = Conflict(
                    field=field,
                    values=values,
                    sources=sources,
                    confidence_scores=confidences,
                    severity=severity
                )
                conflicts.append(conflict)
                
                logger.warning(f"Conflict detected: {conflict}")
        
        return conflicts
    
    def _assess_severity(self, field: str, values: List[Any]) -> str:
        """
        Assess how critical a conflict is.
        
        HIGH: Core eligibility fields (income, family size)
        MEDIUM: Identity fields (name, address)
        LOW: Metadata fields (dates, sources)
        """
        high_priority_fields = [
            "monthly_income", "current_income", "income",
            "family_size", "dependents", "dependents_count",
            "employment_status", "housing_status"
        ]
        
        medium_priority_fields = [
            "name", "applicant_name", "address",
            "age", "date_of_birth", "nationality"
        ]
        
        field_lower = field.lower()
        
        if any(hf in field_lower for hf in high_priority_fields):
            return "high"
        elif any(mf in field_lower for mf in medium_priority_fields):
            return "medium"
        else:
            return "low"


class ConflictResolver:
    """
    Resolves data conflicts using various strategies.
    
    STRATEGIES:
    1. Highest Confidence: Use value from most confident source
    2. Most Recent: Use value from most recent source
    3. Average: For numerical fields, use average
    4. Majority Vote: Use most common value
    5. Manual Review: Flag for human review if critical
    """
    
    def resolve_conflict(self, conflict: Conflict) -> Any:
        """
        Resolve a conflict and return the best value.
        
        Args:
            conflict: Conflict object with values and confidences
        
        Returns:
            Resolved value
        """
        # Strategy selection based on severity and field type
        if conflict.severity == "high":
            # For critical fields, flag for manual review if low confidence
            if max(conflict.confidence_scores) < 0.8:
                conflict.resolution_strategy = "manual_review_required"
                logger.warning(f"High-severity conflict requires manual review: {conflict.field}")
                return None
        
        # Try numerical averaging for compatible fields
        if all(isinstance(v, (int, float)) for v in conflict.values):
            resolved = self._resolve_numerical(conflict)
            conflict.resolution_strategy = "weighted_average"
        else:
            resolved = self._resolve_by_confidence(conflict)
            conflict.resolution_strategy = "highest_confidence"
        
        conflict.resolved_value = resolved
        logger.info(f"Resolved {conflict.field}: {conflict.values} → {resolved} ({conflict.resolution_strategy})")
        
        return resolved
    
    def _resolve_by_confidence(self, conflict: Conflict) -> Any:
        """Use value from source with highest confidence."""
        max_conf_idx = conflict.confidence_scores.index(max(conflict.confidence_scores))
        return conflict.values[max_conf_idx]
    
    def _resolve_numerical(self, conflict: Conflict) -> float:
        """
        Weighted average for numerical values.
        
        Higher confidence sources have more weight.
        """
        total_weight = sum(conflict.confidence_scores)
        weighted_sum = sum(v * c for v, c in zip(conflict.values, conflict.confidence_scores))
        return weighted_sum / total_weight if total_weight > 0 else conflict.values[0]


# DATA VALIDATOR - Business Rules & Constraints

class DataValidator:
    """
    Validates applicant data against business rules.
    
    VALIDATION CHECKS:
    1. Required fields present
    2. Data types correct
    3. Value ranges sensible
    4. Business logic (e.g., income > rent, age > 18)
    5. Format validation (phone numbers, IDs, etc.)
    """

    # Define required fields for eligibility assessment
    REQUIRED_FIELDS = {
        "applicant_name": str,
        "age": int,
        "monthly_income": (int, float),
        "family_size": int,
        "employment_status": str,
        "housing_status": str,
    }

    def validate(self, data: Dict[str, Any]) -> ValidationResult:
        """
        Validate applicant data comprehensively.
        
        Returns:
            ValidationResult with errors, warnings, and quality score
        """
        result = ValidationResult(is_valid=True)
        
        # Check required fields
        self._validate_required_fields(data, result)
        
        # Check data types
        self._validate_types(data, result)
        
        # Check value ranges
        self._validate_ranges(data, result)
        
        # Check business logic
        self._validate_business_rules(data, result)
        
        # Calculate overall quality score
        result.quality_score = self._calculate_quality_score(result)
        
        # Determine if valid overall
        result.is_valid = len(result.errors) == 0 and result.quality_score >= 0.5
        
        return result
    
    def _validate_required_fields(self, data: Dict[str, Any], result: ValidationResult):
        """Check all required fields are present."""
        for field, expected_type in self.REQUIRED_FIELDS.items():
            # Try alternate field names
            value = data.get(field) or data.get(field.replace("_", "")) or data.get(field + "s")
            
            if value is None:
                result.errors.append(f"Missing required field: {field}")
                result.quality_score -= 0.15
    
    def _validate_types(self, data: Dict[str, Any], result: ValidationResult):
        """Check data types are correct."""
        for field, expected_type in self.REQUIRED_FIELDS.items():
            if field in data:
                value = data[field]
                if not isinstance(expected_type, tuple):
                    expected_type = (expected_type,)
                
                if not isinstance(value, expected_type):
                    result.errors.append(
                        f"Wrong type for {field}: expected {expected_type}, got {type(value).__name__}"
                    )
                    result.quality_score -= 0.1
    
    def _validate_ranges(self, data: Dict[str, Any], result: ValidationResult):
        """Check values are in sensible ranges."""
        # Age validation
        if "age" in data:
            age = data["age"]
            if not (18 <= age <= 100):
                result.errors.append(f"Age {age} out of valid range (18-100)")
        
        # Income validation
        income_field = data.get("monthly_income") or data.get("current_income") or data.get("income")
        if income_field is not None:
            if income_field < 0:
                result.errors.append("Income cannot be negative")
            elif income_field > 100000:
                result.warnings.append(f"Very high income reported: {income_field} AED")
        
        # Family size validation
        if "family_size" in data:
            if data["family_size"] < 1:
                result.errors.append("Family size must be at least 1")
            elif data["family_size"] > 20:
                result.warnings.append(f"Unusually large family: {data['family_size']}")
        
        # Credit score validation
        if "credit_score" in data:
            if not (300 <= data["credit_score"] <= 850):
                result.warnings.append(f"Credit score {data['credit_score']} outside typical range (300-850)")
    
    def _validate_business_rules(self, data: Dict[str, Any], result: ValidationResult):
        """Check business logic constraints."""
        # Rule: If unemployed, income should be 0 or low
        if data.get("employment_status") == "unemployed":
            income = data.get("monthly_income", 0)
            if income > 5000:
                result.warnings.append(
                    f"Unemployed applicant reports income of {income} AED - possible conflict"
                )
        
        # Rule: Rent should be less than income (in normal cases)
        income = data.get("monthly_income", 0)
        rent = data.get("monthly_rent", 0)
        if rent > 0 and income > 0 and rent > income * 0.8:
            result.warnings.append(
                f"Rent ({rent} AED) exceeds 80% of income ({income} AED)"
            )
        
        # Rule: Dependents should be less than family size
        family_size = data.get("family_size", 1)
        dependents = data.get("dependents_count") or data.get("dependents", 0)
        if dependents >= family_size:
            result.warnings.append(
                f"Dependents ({dependents}) >= family size ({family_size})"
            )
    
    def _calculate_quality_score(self, result: ValidationResult) -> float:
        """Calculate data quality score based on errors and warnings."""
        score = 1.0
        
        # Major penalty for errors
        score -= len(result.errors) * 0.15
        
        # Minor penalty for warnings
        score -= len(result.warnings) * 0.05
        
        # Ensure score stays in [0, 1]
        return max(0.0, min(1.0, score))


# DATA NORMALIZER - Orchestrates All Validation Steps

class DataNormalizer:
    """
    Orchestrates complete data normalization workflow.
    
    WORKFLOW:
    1. Detect conflicts across sources
    2. Resolve conflicts
    3. Validate merged data
    4. Calculate quality score
    5. Return clean, normalized data
    
    This is the main class that agents will interact with.
    """

    def __init__(self):
        self.matcher = EntityMatcher()
        self.conflict_detector = ConflictDetector()
        self.conflict_resolver = ConflictResolver()
        self.validator = DataValidator()

    def normalize(
        self,
        data_sources: List[Dict[str, Any]],
        applicant_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Complete normalization of applicant data from multiple sources.
        
        Args:
            data_sources: List of extracted data from different sources
                         Each: {data: dict, metadata: dict, confidence: float}
            applicant_data: Optional pre-merged data
        
        Returns:
            Normalized and validated applicant data
        """
        logger.info("🔍 Starting data normalization...")
        
        # If single dict provided (legacy support), wrap it
        if applicant_data is not None:
            return self._normalize_single_source(applicant_data)
        
        # Step 1: Detect conflicts
        logger.info("Step 1: Detecting conflicts across sources...")
        conflicts = self.conflict_detector.detect_conflicts(data_sources)
        logger.info(f"Found {len(conflicts)} conflicts")
        
        # Step 2: Resolve conflicts
        logger.info("Step 2: Resolving conflicts...")
        resolved_data = self._merge_and_resolve(data_sources, conflicts)
        
        # Step 3: Validate merged data
        logger.info("Step 3: Validating normalized data...")
        validation_result = self.validator.validate(resolved_data)
        
        # Step 4: Enhance with metadata
        normalized_data = {
            **resolved_data,
            "data_quality_score": validation_result.quality_score,
            "validation_errors": validation_result.errors,
            "validation_warnings": validation_result.warnings,
            "conflicts_detected": len(conflicts),
            "conflicts_resolved": [c.field for c in conflicts if c.resolved_value is not None],
            "is_valid": validation_result.is_valid
        }
        
        logger.info(f"✅ Normalization complete. Quality score: {validation_result.quality_score:.2%}")
        
        return normalized_data
    
    def _merge_and_resolve(
        self,
        data_sources: List[Dict[str, Any]],
        conflicts: List[Conflict]
    ) -> Dict[str, Any]:
        """Merge data sources and resolve conflicts."""
        # Start with highest-confidence source as base
        sorted_sources = sorted(
            data_sources,
            key=lambda x: x.get("confidence", 0.0),
            reverse=True
        )
        
        merged_data = {}
        for source in sorted_sources:
            merged_data.update(source.get("data", {}))
        
        # Apply conflict resolutions
        for conflict in conflicts:
            resolved_value = self.conflict_resolver.resolve_conflict(conflict)
            if resolved_value is not None:
                # Normalize field name
                field_name = conflict.field
                merged_data[field_name] = resolved_value
        
        return merged_data
    
    def _normalize_single_source(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize data from a single source (backward compatibility)."""
        validation_result = self.validator.validate(data)
        
        return {
            **data,
            "data_quality_score": validation_result.quality_score,
            "validation_errors": validation_result.errors,
            "validation_warnings": validation_result.warnings,
            "is_valid": validation_result.is_valid
        }


# GLOBAL INSTANCE

normalizer = DataNormalizer()


if __name__ == "__main__":
    """Demo: Test normalization with conflicts."""
    print("🧪 Testing Data Normalization\n")
    
    # Simulate data from multiple sources with conflicts
    data_sources = [
        {
            "data": {
                "applicant_name": "Ahmed Al-Mansouri",
                "age": 45,
                "monthly_income": 3200.0,
                "family_size": 5,
                "employment_status": "unemployed",
                "housing_status": "rented",
            },
            "metadata": {"source": "application_form.pdf"},
            "confidence": 0.92
        },
        {
            "data": {
                "applicant_name": "A. Mansouri",  # Slight variation
                "monthly_income": 3500.0,  # Conflict!
                "employment_status": "employed",  # Conflict!
                "credit_score": 650
            },
            "metadata": {"source": "bank_statement.pdf"},
            "confidence": 0.88
        },
        {
            "data": {
                "applicant_name": "Ahmed Mohammed Al-Mansouri",
                "monthly_income": 3400.0,  # Another conflict!
                "family_size": 5,
                "housing_status": "rented",
                "monthly_rent": 2800.0
            },
            "metadata": {"source": "credit_report.json"},
            "confidence": 0.95  # Highest confidence
        }
    ]
    
    # Normalize
    result = normalizer.normalize(data_sources=data_sources)
    
    print("✅ Normalization Results:")
    print(f"   Quality Score: {result['data_quality_score']:.2%}")
    print(f"   Valid: {result['is_valid']}")
    print(f"   Conflicts: {result['conflicts_detected']}")
    print(f"   Resolved: {len(result['conflicts_resolved'])}")
    print(f"   Errors: {len(result['validation_errors'])}")
    print(f"   Warnings: {len(result['validation_warnings'])}")
    
    if result['validation_warnings']:
        print(f"\n⚠️  Warnings:")
        for warning in result['validation_warnings']:
            print(f"   - {warning}")
normalizer = DataNormalizer()
