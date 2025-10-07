#!/bin/bash

echo "=== GitHub Repository Setup ==="
echo "This script will help you push your ard_debate repository to GitHub."
echo ""

# Check if we're in the right directory
if [ ! -f "actionplan.md" ]; then
    echo "Error: Please run this script from the ard_debate directory"
    exit 1
fi

echo "Current directory: $(pwd)"
echo "Files in directory:"
ls -la
echo ""

echo "Git status:"
git status
echo ""

echo "=== Authentication Required ==="
echo "You need to provide your GitHub credentials:"
echo "1. Username: Your GitHub username"
echo "2. Password: Use a Personal Access Token (not your GitHub password)"
echo ""
echo "To create a Personal Access Token:"
echo "1. Go to GitHub.com → Settings → Developer settings → Personal access tokens"
echo "2. Generate new token (classic) with 'repo' scope"
echo "3. Copy the token and use it as your password"
echo ""

# Try to push
echo "Attempting to push to GitHub..."
echo "You will be prompted for your GitHub username and token."
echo ""

git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Successfully pushed to GitHub!"
    echo "Your repository is now available at: https://github.com/ninjutsoo/ard_debate"
    echo ""
    echo "=== Next Steps for Automatic Syncing ==="
    echo "To sync future changes, use these commands:"
    echo "  git add ."
    echo "  git commit -m 'Your commit message'"
    echo "  git push"
    echo ""
    echo "Or set up automatic syncing with:"
    echo "  ./setup_auto_sync.sh"
else
    echo ""
    echo "❌ Push failed. Please check your credentials and try again."
    echo "Make sure you have:"
    echo "1. Created a Personal Access Token on GitHub"
    echo "2. Used the token as your password (not your GitHub password)"
fi
