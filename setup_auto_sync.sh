#!/bin/bash

echo "=== Setting up Automatic GitHub Syncing ==="
echo ""

# Create a git hook for automatic pushing
echo "Setting up post-commit hook for automatic syncing..."

cat > .git/hooks/post-commit << 'EOF'
#!/bin/bash
echo "Auto-syncing to GitHub..."
git push origin main
if [ $? -eq 0 ]; then
    echo "✅ Successfully synced to GitHub!"
else
    echo "❌ Failed to sync to GitHub. Run 'git push' manually."
fi
EOF

chmod +x .git/hooks/post-commit

echo "✅ Post-commit hook installed!"
echo ""
echo "Now every time you commit changes, they will automatically sync to GitHub."
echo ""
echo "=== Manual Sync Commands ==="
echo "If you prefer manual control, use these commands:"
echo "  git add .                    # Stage all changes"
echo "  git commit -m 'message'     # Commit changes"
echo "  git push                    # Push to GitHub"
echo ""
echo "=== Check Status ==="
echo "To check your repository status:"
echo "  git status                  # See what's changed"
echo "  git log --oneline           # See commit history"
echo "  git remote -v               # Check GitHub connection"
echo ""
echo "Your repository is ready for automatic syncing!"
