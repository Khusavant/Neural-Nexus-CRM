#!/usr/bin/env bash
# ==============================================================================
# Oracle Cloud Free Tier — Automated Production Deployment Script
# Deploys Neural Nexus CRM Backend with 300,000 rows on Oracle Ampere A1 (24GB RAM)
# ==============================================================================

set -e

echo "🚀 Starting Oracle Cloud Deployment for Neural Nexus CRM..."

# 1. Update system & install dependencies
sudo apt-get update -y
sudo apt-get install -y docker.io docker-compose git curl iptables-persistent

# 2. Start and enable Docker
sudo systemctl enable --now docker
sudo usermod -aG docker $USER

# 3. Configure Oracle Linux / Ubuntu iptables firewall for inbound HTTP
echo "🔓 Opening firewall ports 80, 443, and 8000..."
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8000 -j ACCEPT || true
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT || true
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT || true
sudo netfilter-persistent save || true

# 4. Set environment variables for 300,000 full dataset scale
export SEED_RECORDS=300000
export AUTO_SEED=true

# 5. Build and launch Docker container
echo "🏗️ Building Docker container for 300,000 row scale..."
sudo docker-compose down || true
sudo docker-compose build --build-arg SEED_RECORDS=300000
sudo docker-compose up -d backend

echo "======================================================================"
echo "🎉 Neural Nexus CRM Backend is LIVE on Oracle Cloud!"
echo "📍 Access API: http://$(curl -s ifconfig.me):8000"
echo "📊 Interactive Docs: http://$(curl -s ifconfig.me):8000/docs"
echo "======================================================================"
