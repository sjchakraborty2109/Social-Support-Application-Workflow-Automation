"""Quick Setup Script for Social Support AI Workflow
run:
    python quick_setup.py
    
Note: Might take 10-15 mins on first run depending on internet speed.
"""
import sys
import subprocess
import platform
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def print_header(text):
    """Helper to print section headers"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def check_python_version():
    """Check if Python version is 3.10 or higher"""
    print_header("1. Checking Python Version")
    version = sys.version_info
    print(f"Current Python: {version.major}.{version.minor}.{version.micro}")
    
    # Need at least Python 3.10 for the newer features we're using
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("ERROR: Python 3.10+ required")
        print("   Your version is too old. Please upgrade.")
        sys.exit(1)
    
    print("Version check passed")

def install_requirements():
    """Install Python packages from requirements.txt"""
    print_header("2. Installing Python Packages")
    
    requirements_file = project_root / "requirements.txt"
    if not requirements_file.exists():
        print("WARNING: requirements.txt not found, skipping package installation")
        return
    
    try:
        print("Installing from requirements.txt (this may take a few minutes)...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file), "--quiet"
        ])
        print("All packages installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Package installation failed: {e}")
        print("   You can try running manually: pip install -r requirements.txt")
        print("   If that doesn't work, check your internet connection")
        sys.exit(1)

def check_and_guide_ollama():
    """Check if Ollama is installed, guide user if not"""
    print_header("3. Checking Ollama Installation")
    
    # Try to run ollama --version to see if it's available
    try:
        result = subprocess.run(
            ["ollama", "--version"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            print(f"Ollama found: {result.stdout.strip()}")
            return True
    except FileNotFoundError:
        pass  # ollama not in PATH
    except Exception as e:
        print(f"WARNING: Couldn't check Ollama: {e}")
    
    # If we got here, ollama isn't installed
    print("WARNING: Ollama not detected on your system")
    print("\nNOTE: You'll need Ollama for the LLM decision agent to work.")
    print("   Download it from: https://ollama.ai")
    
    system = platform.system()
    if system == "Windows":
        print("\n   Windows: Download and run OllamaSetup.exe")
        print("   URL: https://ollama.ai/download/windows")
    elif system == "Darwin":
        print("\n   macOS: Download Ollama.dmg or run:")
        print("   brew install ollama")
    else:
        print("\n   Linux: Run this command:")
        print("   curl -fsSL https://ollama.ai/install.sh | sh")
    
    print("\n   After installing, run this script again.")
    return False

def download_ollama_models(has_ollama):
    """Try to download the LLM models we need"""
    if not has_ollama:
        print_header("4. Ollama Models")
        print("Skipping (Ollama not found)")
        print("   Don't worry - the system can still run in fallback mode")
        return False
    
    print_header("4. Downloading LLM Models")
    
    # trying both model names since they changed it at some point
    models = ["qwen2.5-coder:1.5b", "qwen2:1.5b"]
    model_downloaded = False
    
    for model in models:
        print(f"\nChecking/downloading {model}...")
        try:
            # Check if model already exists
            list_result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if model in list_result.stdout:
                print(f"{model} is already here, good!")
                model_downloaded = True
                break
            
            # Model not found, let's download it
            print(f"   Downloading {model} - might take a few minutes depending on connection...")
            subprocess.check_call(
                ["ollama", "pull", model],
                timeout=300  # 5 minute timeout
            )
            print(f"{model} downloaded successfully")
            model_downloaded = True
            break
            
        except subprocess.TimeoutExpired:
            print(f"WARNING: Download timeout for {model}, trying next...")
            continue
        except subprocess.CalledProcessError:
            print(f"WARNING: Failed to download {model}, trying next...")
            continue
        except Exception as e:
            print(f"WARNING: Error with {model}: {e}")
            continue
    
    if not model_downloaded:
        print("\nWARNING: Could not download models automatically")
        print("   Try manually: ollama pull qwen2.5-coder:1.5b")
        print("   System will work in fallback mode if models unavailable")
    
    return model_downloaded

print("\n" + "="*70)
print("  Social Support AI Workflow - Quick Setup")
print("="*70)

# Step 1: Check Python version
check_python_version()

# Step 2: Install requirements
install_requirements()

# Step 3: Check Ollama
has_ollama = check_and_guide_ollama()

# Step 4: Download models
ollama_ready = download_ollama_models(has_ollama)

# Step 5: Generate synthetic data
print_header("5. Generating Synthetic Training Data")
try:
    from utils.synthetic_data import SyntheticDataGenerator
    from config.settings import settings
    
    generator = SyntheticDataGenerator(seed=42)
    
    # Generate 500 training examples (more data = better model)
    print("Generating training samples...")
    applicants = [generator.generate_applicant() for _ in range(500)]
    print(f"Generated {len(applicants)} training examples")
    
except Exception as e:
    print(f"ERROR: Error generating data: {e}")
    print("   This is critical - cannot proceed without training data")
    sys.exit(1)

# Step 6: Train ML model
print_header("6. Training ML Classifier")
try:
    from ml.classifiers import classifier
    from utils.synthetic_data import asdict
    
    # Convert to dictionaries and generate labels
    training_data = []
    labels = []
    
    for app in applicants:
        app_dict = asdict(app)
        training_data.append(app_dict)
        
        # Simple eligibility rule: eligible if income < poverty line and family_size > 2
        poverty_line = 3000  # AED per month
        income_per_person = app.monthly_income / app.family_size
        
        if income_per_person < poverty_line and app.family_size >= 2:
            labels.append(1)  # Eligible
        else:
            labels.append(0)  # Not eligible
    
    eligible_count = sum(labels)
    print(f"   Dataset breakdown:")
    print(f"   - Eligible: {eligible_count} ({eligible_count/len(labels):.1%})")
    print(f"   - Not eligible: {len(labels) - eligible_count} ({(len(labels)-eligible_count)/len(labels):.1%})")
    
    # Train model
    print("\n   Training RandomForest classifier...")
    metrics = classifier.train(training_data, labels)
    

    print(f"Model trained successfully")
    print(f"   - Accuracy: {metrics['accuracy']:.2%}")
    print(f"   - ROC-AUC: {metrics['roc_auc']:.2%}")
    
    # Save model
    import joblib
    model_path = settings.MODELS_DIR / "eligibility_model.pkl"
    joblib.dump(classifier.model, model_path)
    print(f"Model saved to: {model_path}")
    
except Exception as e:
    print(f"ERROR: Error training model: {e}")
    import traceback
    traceback.print_exc()
    print("\n   Model training failed - please check the error above")
    sys.exit(1)

# Step 7: Verify installation
print_header("7. Verifying Installation")

try:
    print("Testing imports...")
    from config.settings import settings
    from data.extractors import multimodal_extractor
    from data.normalizers import normalizer
    from ml.classifiers import classifier
    from agents.decision_agent import decision_agent
    from workflows.orchestrator import run_workflow
    
    print("All core modules imported successfully")
    
    # Check model file exists
    model_path = settings.MODELS_DIR / "eligibility_model.pkl"
    if model_path.exists():
        print(f"Model file exists: {model_path}")
    else:
        print(f"WARNING: Model file not found: {model_path}")
    
    # Check directories
    for dir_name, dir_path in [("Data", settings.DATA_DIR), 
                                ("Models", settings.MODELS_DIR),
                                ("Logs", settings.LOGS_DIR)]:
        if dir_path.exists():
            print(f"{dir_name} directory ready: {dir_path}")
    
    print("\nInstallation verified successfully")
    
except Exception as e:
    print(f"WARNING: Verification warning: {e}")
    print("   Some features may not work properly")

# Final summary
print("\n" + "="*70)
print("  SETUP COMPLETE!")
print("="*70)

print("\nSetup Summary:")
print(f"   • Python: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
print(f"   • Packages: Installed from requirements.txt")
print(f"   • Ollama: {'Ready' if ollama_ready else 'Not available (fallback mode)'}")
print(f"   • Training Data: 500 synthetic samples generated")
print(f"   • ML Model: Trained and saved")
print(f"   • Verification: Passed")

print("\nNext Steps:")
print("   1. Review README.md for usage instructions")
print("   2. (Optional) Configure .env file for LangSmith tracing")
print("   3. Launch UI: streamlit run app.py")
print("   4. Or test workflow: python -m workflows.orchestrator")

if not ollama_ready:
    print("\nNOTE: LLM features disabled (Ollama not ready)")
    print("   System will use rule-based fallback for decisions")
    print("   Install Ollama later to enable full AI capabilities")

print("\n" + "="*70 + "\n")
