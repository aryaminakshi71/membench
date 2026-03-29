# Upload MemBench to PyPI

## Prerequisites

1. **Create PyPI Account**
   - Go to: https://pypi.org/account/register/
   - Register with your email
   - Verify your email address

2. **Get API Token**
   - Log in to PyPI
   - Go to Account Settings > API Tokens
   - Click "Add API Token"
   - Name: "membench-github-actions"
   - Scope: "Entire account" (or specific project if it exists)
   - Copy the token (starts with "pypi-")

3. **Add Token to GitHub**
   - Go to your GitHub repo: https://github.com/minakshi-arya/membench/settings/secrets/actions
   - Click "New repository secret"
   - Name: `PYPI_API_TOKEN`
   - Value: Paste your PyPI token
   - Click "Add secret"

## Method 1: Automatic (Recommended) - GitHub Actions

1. Create a release on GitHub:
   - Go to https://github.com/minakshi-arya/membench/releases
   - Click "Draft a new release"
   - Tag version: `v1.0.0`
   - Release title: "MemBench v1.0.0 - Initial Release"
   - Description: 
     ```
     🎉 Initial release of MemBench framework!
     
     Features:
     - 12 capability dimension evaluation
     - 5 benchmark datasets
     - 6 built-in memory systems
     - Python API and CLI
     - LaTeX/Markdown report generation
     
     Installation: pip install membench
     ```
   - Click "Publish release"

2. The GitHub Actions workflow (`.github/workflows/publish.yml`) will automatically:
   - Build the package
   - Upload to PyPI
   
3. Wait ~2 minutes, then verify:
   - Visit: https://pypi.org/project/membench/
   - You should see your package!

## Method 2: Manual Upload

If you prefer manual control:

```bash
# 1. Install build tools
pip install build twine

# 2. Build the package
cd /Users/aryaminakshi/Desktop/LLMicaai/05_MemBench_Comprehensive_Memory_Evaluation
python -m build

# 3. Check the package
twine check dist/*

# 4. Upload to PyPI (requires your PyPI username/password or token)
twine upload dist/*
# Enter your PyPI API token when prompted for password
# Leave username blank when using token

# 5. Verify
# Visit: https://pypi.org/project/membench/
```

## Verification

After uploading, verify the package works:

```bash
# Install from PyPI
pip install membench

# Test installation
membench info
membench list-datasets

# Run example
python -c "from membench import MemBenchEvaluator; print('✓ MemBench installed successfully!')"
```

## Troubleshooting

**Error: "File already exists"**
- You can't upload the same version twice
- Increment version in `setup.py` (e.g., 1.0.0 → 1.0.1)
- Rebuild and upload

**Error: "Invalid API Token"**
- Make sure you copied the entire token including "pypi-" prefix
- Regenerate token on PyPI if needed
- Update GitHub secret with new token

**Package not visible on PyPI**
- Wait 2-5 minutes after upload
- PyPI takes time to index new packages
- Clear browser cache and refresh

## Post-Upload Checklist

- [ ] Package visible on https://pypi.org/project/membench/
- [ ] Installation works: `pip install membench`
- [ ] CLI works: `membench info`
- [ ] Python import works: `from membench import MemBenchEvaluator`
- [ ] GitHub repo has release notes
- [ ] Update README badge to show PyPI version

## Next Steps After PyPI Upload

1. **Update Paper**
   - Change installation instructions from "Coming soon" to "pip install membench"
   - Add PyPI badge to README

2. **Share on Social Media**
   - Tweet about the release
   - Post on LinkedIn
   - Share on relevant subreddits (r/MachineLearning, r/LanguageTechnology)

3. **Submit to Conferences**
   - Now you can cite the actual package in your paper
   - Include PyPI link in paper
   - Submit to NeurIPS/ICML/ACL

4. **Monitor Issues**
   - Watch GitHub issues for bug reports
   - Respond to user questions
   - Plan v1.1.0 improvements

## Important Notes

- ⚠️ **Version numbers matter**: Once uploaded, you CANNOT delete versions from PyPI
- ⚠️ **Be careful**: Always test locally before uploading to PyPI
- ✅ **Good practice**: Use TestPyPI first for practice uploads
  - https://test.pypi.org/
  - Upload there first to test the process

## PyPI Project Page Setup

After first upload, customize your PyPI page:

1. Go to https://pypi.org/manage/project/membench/
2. Add description, links to docs, GitHub
3. Add classifiers (Python version, topics)
4. Upload documentation
5. Set up release notifications

---

**Your framework will be live and pip-installable worldwide! 🎉**
