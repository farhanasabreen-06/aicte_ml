import os
import sys
import importlib

def test_system_integrity():
    print("--- System Integrity Check ---")
    
    # 1. Check Directory Structure
    required_dirs = [
        'data/raw',
        'notebooks',
        'src/data',
        'src/models',
        'src/utils',
        'src/visualization',
        'src/models/saved/distilbert'
    ]
    
    missing_dirs = []
    for d in required_dirs:
        if not os.path.exists(d):
            missing_dirs.append(d)
    
    if missing_dirs:
        print(f"❌ Missing Directories: {missing_dirs}")
    else:
        print("✅ Directory Structure OK")

    # 2. Check Key Files
    required_files = [
        'requirements.txt',
        'README.md',
        'src/app.py',
        'src/dashboard.py',
        'src/data/make_dataset.py',
        'src/data/preprocess.py',
        'src/models/train_baseline.py',
        'src/models/train_transformer.py',
        'src/models/saved/distilbert/model.safetensors', # Huggingface model file
        'src/models/saved/distilbert/config.json'
    ]
    
    missing_files = []
    for f in required_files:
        if not os.path.exists(f):
            missing_files.append(f)
            
    if missing_files:
        print(f"❌ Missing Files: {missing_files}")
    else:
        print("✅ Key Files OK")

    # 3. Check Imports
    modules_to_check = [
        'pandas', 'numpy', 'torch', 'transformers', 'sklearn', 'streamlit', 'librosa'
    ]
    
    failed_imports = []
    for module in modules_to_check:
        try:
            importlib.import_module(module)
        except ImportError:
            failed_imports.append(module)
            
    if failed_imports:
        print(f"❌ Failed to import: {failed_imports}")
    else:
        print("✅ Dependencies OK")

    if not missing_dirs and not missing_files and not failed_imports:
        print("\n🎉 SYSTEM INTEGRITY VERIFIED. READY FOR DEPLOYMENT.")
    else:
        print("\n⚠️ SYSTEM ISSUES DETECTED.")

if __name__ == "__main__":
    test_system_integrity()
