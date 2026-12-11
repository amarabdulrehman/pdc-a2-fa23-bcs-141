#!/usr/bin/env bash
# Ubuntu 24.04 VM (EC2 t3.medium / 4 GB+, 30 GB disk). Open inbound ports 22, 8080 (Jenkins), 8000 (app).
set -euo pipefail
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile \
  && echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
sudo apt-get update
sudo apt-get install -y fontconfig openjdk-21-jre docker.io git python3-pip curl
sudo mkdir -p /etc/apt/keyrings
sudo wget -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list > /dev/null
sudo apt-get update && sudo apt-get install -y jenkins
sudo pip3 install --break-system-packages kaggle
sudo usermod -aG docker jenkins && sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker jenkins && sudo systemctl restart jenkins
echo "Jenkins: http://$(curl -s ifconfig.me):8080   initial password:"; sudo cat /var/lib/jenkins/secrets/initialAdminPassword
