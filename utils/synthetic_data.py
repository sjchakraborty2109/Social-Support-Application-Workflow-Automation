"""Synthetic Data Generator for Testing"""

import random
import string
from typing import Dict, List, Any, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import json


# Sample data pools - names, cities, etc. in English and Arabic

ARABIC_FIRST_NAMES = [
    "محمد", "أحمد", "علي", "حسن", "فاطمة", "عائشة", "زينب", "مريم",
    "عبدالله", "خالد", "سارة", "نور", "ليلى", "ياسمين", "عمر", "يوسف"
]

ARABIC_LAST_NAMES = [
    "المنصوري", "الشامسي", "الكعبي", "المهيري", "النعيمي", "الظاهري",
    "البلوشي", "الحمادي", "العامري", "السويدي"
]

ENGLISH_FIRST_NAMES = [
    "Ahmed", "Mohammed", "Ali", "Hassan", "Fatima", "Aisha", "Zainab", "Mariam",
    "Abdullah", "Khalid", "Sarah", "Noor", "Layla", "Yasmin", "Omar", "Youssef",
    "John", "Emma", "David", "Sophie", "Michael", "Lisa"
]

ENGLISH_LAST_NAMES = [
    "Al-Mansouri", "Al-Shamsi", "Al-Kaabi", "Al-Muhairi", "Al-Nuaimi", "Al-Dhaheri",
    "Al-Balushi", "Al-Hammadi", "Al-Ameri", "Al-Suwaidi", "Smith", "Johnson", "Brown"
]

# Emirates in the UAE
ARABIC_CITIES = ["دبي", "أبوظبي", "الشارقة", "عجمان", "رأس الخيمة", "الفجيرة", "أم القيوين"]
ENGLISH_CITIES = ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Ras Al Khaimah", "Fujairah", "Umm Al Quwain"]

ARABIC_STREETS = ["شارع الشيخ زايد", "شارع الجمهورية", "شارع الخليج", "شارع النصر"]
ENGLISH_STREETS = ["Sheikh Zayed Road", "Jumeirah Street", "Al Wasl Road", "Beach Road"]

EMPLOYMENT_STATUSES = ["employed", "unemployed", "self_employed", "retired"]
HOUSING_STATUSES = ["owned", "rented", "subsidized", "no_shelter"]
EDUCATION_LEVELS = ["none", "primary", "secondary", "diploma", "bachelor", "master", "phd"]


# DATA CLASSES

@dataclass
class ApplicantProfile:
    """Complete applicant profile with all fields."""
    # Identifiers
    applicant_id: str
    application_date: str
    
    # Personal Information
    name_english: str
    name_arabic: str
    age: int
    nationality: str
    
    # Family Information
    family_size: int
    dependents_count: int
    marital_status: str
    
    # Financial Information
    monthly_income: float
    employment_status: str
    employment_history_years: float
    has_bank_account: bool
    
    # Housing Information
    housing_status: str
    monthly_rent: float
    address_english: str
    address_arabic: str
    
    # Credit Information
    credit_score: int
    outstanding_debt: float
    
    # Education & Skills
    education_level: str
    has_technical_skills: bool
    
    # Documents (simulated file paths)
    documents: List[str]
    
    # Data Quality Indicators
    data_quality_score: float
    has_conflicts: bool
    conflict_details: List[str]


class SyntheticDataGenerator:
    
    def __init__(self, seed: int = 42):
        """Initialize with seed for reproducible data."""
        random.seed(seed)
        self.applicant_counter = 0
    
    def generate_name(self, language: str = "both") -> Tuple[str, str]:
        """Generate name in English and Arabic."""
        if language == "arabic":
            first = random.choice(ARABIC_FIRST_NAMES)
            last = random.choice(ARABIC_LAST_NAMES)
            return f"{first} {last}", f"{first} {last}"
        else:
            first_en = random.choice(ENGLISH_FIRST_NAMES)
            last_en = random.choice(ENGLISH_LAST_NAMES)
            first_ar = random.choice(ARABIC_FIRST_NAMES)
            last_ar = random.choice(ARABIC_LAST_NAMES)
            return f"{first_en} {last_en}", f"{first_ar} {last_ar}"
    
    def generate_address(self) -> Tuple[str, str]:
        """Generate address in English and Arabic."""
        city_en = random.choice(ENGLISH_CITIES)
        city_ar = random.choice(ARABIC_CITIES)
        street_en = random.choice(ENGLISH_STREETS)
        street_ar = random.choice(ARABIC_STREETS)
        building = random.randint(1, 500)
        
        addr_en = f"{building} {street_en}, {city_en}, UAE"
        addr_ar = f"مبنى {building}، {street_ar}، {city_ar}، الإمارات"
        
        return addr_en, addr_ar
    
    def generate_income(self, employment_status: str) -> float:
        """Generate realistic income based on employment."""
        if employment_status == "unemployed":
            return 0.0
        elif employment_status == "employed":
            # Normal distribution around 8000 AED
            return max(1000, random.gauss(8000, 3000))
        elif employment_status == "self_employed":
            # More variable income
            return max(500, random.gauss(6000, 4000))
        else:  # retired
            return random.uniform(2000, 5000)
    
    def generate_applicant(
        self,
        include_conflicts: bool = None,
        language_preference: str = "both"
    ) -> ApplicantProfile:
        """
        Generate a single applicant profile.
        
        Args:
            include_conflicts: Force conflicts for testing (random if None)
            language_preference: "english", "arabic", or "both"
        """
        self.applicant_counter += 1
        applicant_id = f"APP-{self.applicant_counter:05d}"
        
        # Decide if this applicant should have data conflicts (10% chance)
        if include_conflicts is None:
            has_conflicts = random.random() < 0.10
        else:
            has_conflicts = include_conflicts
        
        # Generate basic information
        name_en, name_ar = self.generate_name(language_preference)
        address_en, address_ar = self.generate_address()
        age = random.randint(18, 75)
        
        # Family information
        marital_status = random.choice(["single", "married", "divorced", "widowed"])
        if marital_status == "single":
            family_size = random.randint(1, 2)
            dependents = random.randint(0, 1)
        else:
            family_size = random.randint(2, 8)
            dependents = family_size - 1 if family_size > 1 else 0
        
        # Employment and income
        employment_status = random.choice(EMPLOYMENT_STATUSES)
        monthly_income = self.generate_income(employment_status)
        employment_years = random.uniform(0, age - 18) if employment_status != "unemployed" else 0
        
        # Housing
        housing_status = random.choice(HOUSING_STATUSES)
        if housing_status == "rented":
            monthly_rent = random.uniform(1500, 8000)
        elif housing_status == "owned":
            monthly_rent = 0.0
        elif housing_status == "subsidized":
            monthly_rent = random.uniform(200, 1000)
        else:  # no_shelter
            monthly_rent = 0.0
        
        # Credit and debt
        credit_score = random.randint(300, 850)
        outstanding_debt = random.uniform(0, 50000) if credit_score < 700 else random.uniform(0, 20000)
        
        # Education
        education_level = random.choice(EDUCATION_LEVELS)
        has_technical_skills = random.random() < 0.3  # 30% have technical skills
        
        # Banking
        has_bank_account = random.random() < 0.85  # 85% have bank accounts
        
        # Simulate documents
        documents = [
            f"docs/{applicant_id}_application_form.pdf",
            f"docs/{applicant_id}_emirates_id.jpg",
        ]
        if has_bank_account:
            documents.append(f"docs/{applicant_id}_bank_statement.pdf")
        if employment_status == "employed":
            documents.append(f"docs/{applicant_id}_employment_letter.pdf")
        documents.append(f"docs/{applicant_id}_credit_report.json")
        
        # Generate conflicts if needed
        conflict_details = []
        data_quality = 1.0
        
        if has_conflicts:
            conflict_types = random.sample([
                "income_mismatch",
                "address_variation",
                "name_spelling",
                "family_size_conflict"
            ], k=random.randint(1, 2))
            
            for conflict_type in conflict_types:
                if conflict_type == "income_mismatch":
                    conflict_details.append(
                        f"Income mismatch: Bank statement shows {monthly_income:.0f} AED, "
                        f"but employer letter shows {monthly_income * 1.15:.0f} AED"
                    )
                    data_quality -= 0.1
                elif conflict_type == "address_variation":
                    conflict_details.append(
                        "Address variation: Emirates ID shows different street number"
                    )
                    data_quality -= 0.05
                elif conflict_type == "name_spelling":
                    conflict_details.append(
                        f"Name spelling: Form has '{name_en}', ID has '{name_en.replace(' ', '-')}'"
                    )
                    data_quality -= 0.05
                elif conflict_type == "family_size_conflict":
                    conflict_details.append(
                        f"Family size: Application says {family_size}, "
                        f"but documents mention {family_size + 1} members"
                    )
                    data_quality -= 0.1
        
        data_quality = max(0.5, data_quality)  # Minimum 50% quality
        
        # Create profile
        profile = ApplicantProfile(
            applicant_id=applicant_id,
            application_date=datetime.now().strftime("%Y-%m-%d"),
            name_english=name_en,
            name_arabic=name_ar,
            age=age,
            nationality="UAE" if random.random() < 0.7 else random.choice(["Egypt", "India", "Pakistan", "Philippines"]),
            family_size=family_size,
            dependents_count=dependents,
            marital_status=marital_status,
            monthly_income=round(monthly_income, 2),
            employment_status=employment_status,
            employment_history_years=round(employment_years, 1),
            has_bank_account=has_bank_account,
            housing_status=housing_status,
            monthly_rent=round(monthly_rent, 2),
            address_english=address_en,
            address_arabic=address_ar,
            credit_score=credit_score,
            outstanding_debt=round(outstanding_debt, 2),
            education_level=education_level,
            has_technical_skills=has_technical_skills,
            documents=documents,
            data_quality_score=round(data_quality, 2),
            has_conflicts=has_conflicts,
            conflict_details=conflict_details
        )
        
        return profile
    
    def generate_batch(
        self,
        count: int = 10,
        conflict_rate: float = 0.1
    ) -> List[ApplicantProfile]:
        """
        Generate multiple applicants.
        
        Args:
            count: Number of applicants to generate
            conflict_rate: Percentage with data conflicts (0.0 to 1.0)
        """
        applicants = []
        for i in range(count):
            include_conflicts = random.random() < conflict_rate
            language = random.choice(["english", "both", "both", "both"])  # More English
            applicant = self.generate_applicant(
                include_conflicts=include_conflicts,
                language_preference=language
            )
            applicants.append(applicant)
        return applicants
    
    def save_to_json(self, applicants: List[ApplicantProfile], filepath: str):
        """Save generated data to JSON file."""
        data = [asdict(applicant) for applicant in applicants]
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


# CONVENIENCE FUNCTIONS

def generate_test_data(count: int = 10) -> List[Dict[str, Any]]:
    """Quick function to generate test data."""
    generator = SyntheticDataGenerator()
    applicants = generator.generate_batch(count=count)
    return [asdict(applicant) for applicant in applicants]


if __name__ == "__main__":
    """Demo: Generate and save synthetic data."""
    print("🔧 Generating synthetic test data...")
    
    generator = SyntheticDataGenerator()
    
    # Generate diverse test cases
    applicants = generator.generate_batch(count=20, conflict_rate=0.15)
    
    # Show samples
    print(f"\nGenerated {len(applicants)} applicants\n")
    for i, applicant in enumerate(applicants[:3], 1):
        print(f"Sample {i}:")
        print(f"  ID: {applicant.applicant_id}")
        print(f"  Name: {applicant.name_english} ({applicant.name_arabic})")
        print(f"  Income: {applicant.monthly_income:.0f} AED/month")
        print(f"  Family: {applicant.family_size} members")
        print(f"  Quality: {applicant.data_quality_score:.0%}")
        if applicant.has_conflicts:
            print(f"  Conflicts: {len(applicant.conflict_details)}")
        print()
    
    # Save to file
    output_path = "synthetic_data/test_applicants.json"
    generator.save_to_json(applicants, output_path)
    print(f"💾 Saved to: {output_path}")
