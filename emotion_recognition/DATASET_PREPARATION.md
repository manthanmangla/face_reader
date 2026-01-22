# Dataset Preparation Guide

This guide explains how to prepare your dataset for training the emotion recognition model.

## Required Structure

Your dataset **must** follow this exact structure:

```
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
└── val/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── sad/
    ├── surprise/
    └── neutral/
```

## Image Requirements

### File Format
- **JPG or PNG only** (case-insensitive: .jpg, .jpeg, .png, .JPG, .JPEG, .PNG)
- Other formats will be ignored during training

### Image Quality
- **Faces must be visible** - images should clearly show facial features
- **One dominant face per image** - avoid multiple faces or crowded scenes
- **Good lighting** - avoid overly dark or overexposed images
- **Front-facing preferred** - side profiles may reduce accuracy

### Quantity
- **Minimum: 100 images per class in train/** (less will train, but poorly)
- **Recommended: 200+ images per class in train/** for better results
- **Minimum: 10 images per class in val/** (for validation)
- **Recommended: 20-30% of train size in val/** (e.g., if 100 train, use 20-30 val)

## Dataset Sources

### Public Datasets
1. **FER2013** - Available on Kaggle
   - Contains ~35,000 grayscale images
   - Already labeled with 7 emotions
   - May need to split into train/val

2. **CK+ (Extended Cohn-Kanade)** - Academic dataset
   - High quality, but smaller
   - May need to supplement

3. **AffectNet** - Large-scale dataset
   - Requires academic access
   - Very comprehensive

### Creating Your Own Dataset
1. Collect images from various sources
2. Ensure diversity in:
   - Age, gender, ethnicity
   - Lighting conditions
   - Facial expressions (natural variations)
   - Image backgrounds

## Step-by-Step Preparation

### Step 1: Create Directory Structure

The directories are already created. Verify with:

```bash
ls -R data/
```

### Step 2: Organize Your Images

1. **Collect images** for each emotion class
2. **Split into train/val**:
   - Use 70-80% for training
   - Use 20-30% for validation
   - Maintain class balance in both splits

3. **Place images** in appropriate folders:
   ```
   data/train/angry/image001.jpg
   data/train/angry/image002.jpg
   ...
   data/val/angry/image001.jpg
   ...
   ```

### Step 3: Validate Your Dataset

Run the validation script:

```bash
python utils/validate_dataset.py
```

Or with custom data directory:

```bash
python utils/validate_dataset.py --data_dir /path/to/your/data
```

The script will:
- ✓ Check directory structure
- ✓ Count images per class
- ✓ Verify file formats
- ✓ Warn about insufficient data
- ✓ Provide statistics

### Step 4: Review Warnings

If you see warnings:
- **Low image count**: Add more images to that class
- **Invalid file types**: Remove or convert non-JPG/PNG files
- **Missing directories**: Create the required folders

## Example Dataset Sizes

### Minimum (Will Train, But Poorly)
- Train: 100 images per class (700 total)
- Val: 10 images per class (70 total)
- **Total: 770 images**

### Recommended (Good Results)
- Train: 200-500 images per class (1,400-3,500 total)
- Val: 50-150 images per class (350-1,050 total)
- **Total: 1,750-4,550 images**

### Optimal (Best Results)
- Train: 1,000+ images per class (7,000+ total)
- Val: 200+ images per class (1,400+ total)
- **Total: 8,400+ images**

## Tips for Better Results

1. **Balance your classes** - Similar number of images per emotion
2. **Diverse subjects** - Different people, ages, backgrounds
3. **Natural expressions** - Avoid exaggerated or staged expressions
4. **Quality over quantity** - Clear, well-lit faces are better than many blurry images
5. **Consistent preprocessing** - All images will be resized to 224×224 during training

## Common Issues

### Issue: "Missing train/angry/ directory"
**Solution**: Create the missing directory:
```bash
mkdir -p data/train/angry
```

### Issue: "train/angry/ has only 50 images"
**Solution**: Add more images to reach at least 100 per class

### Issue: "Contains non-image files"
**Solution**: Remove or convert files that aren't .jpg/.png:
```bash
# Find non-image files
find data/train -type f ! -name "*.jpg" ! -name "*.jpeg" ! -name "*.png" ! -name "*.JPG" ! -name "*.JPEG" ! -name "*.PNG"

# Remove them (be careful!)
# find data/train -type f ! -name "*.jpg" ! -name "*.jpeg" ! -name "*.png" -delete
```

### Issue: Images have multiple faces
**Solution**: Either:
- Crop to show only the dominant face
- Use face detection to extract single faces
- Remove images with multiple faces

## Next Steps

Once your dataset is validated:

1. **Review the statistics** from validation script
2. **Fix any errors or warnings**
3. **Run training**:
   ```bash
   python train.py
   ```

## Quick Checklist

- [ ] All 7 emotion directories exist in `data/train/`
- [ ] All 7 emotion directories exist in `data/val/`
- [ ] At least 100 images per class in `train/`
- [ ] At least 10 images per class in `val/`
- [ ] All images are JPG or PNG format
- [ ] Images show clear, visible faces
- [ ] One dominant face per image
- [ ] Validation script passes without errors

---

**Remember**: Dataset quality is more important than code quality. A good dataset will train a good model even with simple code.
