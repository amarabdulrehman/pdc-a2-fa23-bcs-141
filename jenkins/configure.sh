#!/usr/bin/env bash
# One-shot setup on the VM (run as ubuntu from the repo root):  bash jenkins/configure.sh
# Asks for your Kaggle + Docker Hub secrets (typed by you, not echoed), then:
#  - installs Jenkins plugins (git, github, credentials-binding), creates user "admin",
#    sets "Logged-in users can do anything" + "Allow anonymous read access"
#  - stores the secrets as Jenkins credentials "kaggle" and "dockerhub"
#  - creates the Freestyle job "pdc-a2" (Git SCM, GitHub hook trigger, bindings, Execute shell)
#  - starts the Part-I bootstrap (first Kaggle training + first deploy) in the background
set -euo pipefail
REPO=https://github.com/amarabdulrehman/pdc-a2-fa23-bcs-141
JH=/var/lib/jenkins; URL=http://localhost:8080

echo "Waiting for setup_vm.sh to finish installing Jenkins..."
until [ -f /usr/share/java/jenkins.war ] && command -v kaggle >/dev/null && systemctl is-active --quiet jenkins; do sleep 10; done

read -rp  "Kaggle username [amarabdulrehman]: " KU; KU=${KU:-amarabdulrehman}
KK=""; until [ -n "$KK" ]; do read -rsp "Kaggle API token (paste from kaggle.com/settings > API Tokens, hidden): " KK; echo; done
read -rp  "Docker Hub username [amarabdulrehman]: " DU; DU=${DU:-amarabdulrehman}
DT=""; until [ -n "$DT" ]; do read -rsp "Docker Hub access token (paste, hidden): " DT; echo; done

IP=$(curl -s ifconfig.me)
if sudo test -f $JH/.admin_pw && sudo grep -q FullControlOnceLoggedIn $JH/config.xml; then
  PW=$(sudo cat $JH/.admin_pw); FRESH=0; echo "Jenkins security already set up - reusing admin user."
else PW=$(openssl rand -hex 8); FRESH=1; fi
sudo systemctl stop jenkins
if [ "$FRESH" = 1 ]; then
# plugins (+ dependencies) with the official plugin installation manager
PM=$(curl -s https://api.github.com/repos/jenkinsci/plugin-installation-manager-tool/releases/latest | grep -o 'https://[^"]*jenkins-plugin-manager-[0-9.]*\.jar' | head -1)
curl -sL "$PM" -o /tmp/jpm.jar
sudo -u jenkins java -jar /tmp/jpm.jar --war /usr/share/java/jenkins.war --plugin-download-directory $JH/plugins \
  --plugins git github credentials-binding plain-credentials >/tmp/jpm.log 2>&1 || { tail -20 /tmp/jpm.log; exit 1; }
# admin user + authorization, skip setup wizard
echo "$PW" | sudo tee $JH/.admin_pw >/dev/null
sudo mkdir -p $JH/init.groovy.d
sudo tee $JH/init.groovy.d/00-security.groovy >/dev/null <<'GROOVY'
import jenkins.model.*; import hudson.security.*
def j = Jenkins.get()
def realm = new HudsonPrivateSecurityRealm(false)
realm.createAccount("admin", new File(j.rootDir, ".admin_pw").text.trim())
j.setSecurityRealm(realm)
def s = new FullControlOnceLoggedInAuthorizationStrategy(); s.setAllowAnonymousRead(true)
j.setAuthorizationStrategy(s)
j.setInstallState(jenkins.install.InstallState.INITIAL_SETUP_COMPLETED)
j.save()
new File(j.rootDir, "init.groovy.d/00-security.groovy").delete()
GROOVY
fi
# Jenkins URL (the CLI refuses to work without it)
printf "<?xml version='1.1' encoding='UTF-8'?>\n<jenkins.model.JenkinsLocationConfiguration><jenkinsUrl>http://%s:8080/</jenkinsUrl></jenkins.model.JenkinsLocationConfiguration>\n" "$IP" | sudo tee $JH/jenkins.model.JenkinsLocationConfiguration.xml >/dev/null
sudo mkdir -p /etc/systemd/system/jenkins.service.d
printf '[Service]\nEnvironment="JAVA_OPTS=-Djava.awt.headless=true -Djenkins.install.runSetupWizard=false"\n' | sudo tee /etc/systemd/system/jenkins.service.d/override.conf >/dev/null
sudo chown -R jenkins:jenkins $JH
sudo systemctl daemon-reload && sudo systemctl start jenkins
URL=http://$IP:8080   # CLI must use the configured Jenkins URL
until curl -sf $URL/login >/dev/null; do sleep 5; done; sleep 10
curl -s $URL/jnlpJars/jenkins-cli.jar -o /tmp/cli.jar
cli() { java -jar /tmp/cli.jar -s $URL -auth "admin:$PW" "$@"; }

cred() { cat <<XML
<com.cloudbees.plugins.credentials.impl.UsernamePasswordCredentialsImpl>
  <scope>GLOBAL</scope><id>$1</id><description>$1</description><username>$2</username><password>$3</password>
</com.cloudbees.plugins.credentials.impl.UsernamePasswordCredentialsImpl>
XML
}
putcred() { cred "$1" "$2" "$3" | cli create-credentials-by-xml system::system::jenkins _ 2>/dev/null \
  || cred "$1" "$2" "$3" | cli update-credentials-by-xml system::system::jenkins _ "$1"; }
putcred kaggle "$KU" "$KK"; putcred dockerhub "$DU" "$DT"; echo "Credentials saved."

b() { echo "<org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding><credentialsId>$1</credentialsId><usernameVariable>$2</usernameVariable><passwordVariable>$3</passwordVariable></org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>"; }
job_xml() { cat <<XML
<?xml version='1.1' encoding='UTF-8'?>
<project>
  <description>CSC334 A2 (FA23-BCS-141): Food-101 retrain on Kaggle T4 x2 -> gate -> Docker Hub -> redeploy</description>
  <keepDependencies>false</keepDependencies>
  <properties><com.coravy.hudson.plugins.github.GithubProjectProperty><projectUrl>$REPO/</projectUrl></com.coravy.hudson.plugins.github.GithubProjectProperty></properties>
  <scm class="hudson.plugins.git.GitSCM"><configVersion>2</configVersion>
    <userRemoteConfigs><hudson.plugins.git.UserRemoteConfig><url>$REPO.git</url></hudson.plugins.git.UserRemoteConfig></userRemoteConfigs>
    <branches><hudson.plugins.git.BranchSpec><name>*/main</name></hudson.plugins.git.BranchSpec></branches>
  </scm>
  <canRoam>true</canRoam><disabled>false</disabled>
  <triggers><com.cloudbees.jenkins.GitHubPushTrigger><spec></spec></com.cloudbees.jenkins.GitHubPushTrigger></triggers>
  <concurrentBuild>false</concurrentBuild>
  <builders><hudson.tasks.Shell><command>bash jenkins/build.sh</command></hudson.tasks.Shell></builders>
  <buildWrappers><org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper><bindings>
    $(b kaggle KAGGLE_USERNAME KAGGLE_KEY)
    $(b dockerhub DOCKER_USER DOCKER_TOKEN)
  </bindings></org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper></buildWrappers>
</project>
XML
}
job_xml | cli create-job pdc-a2 2>/dev/null || job_xml | cli update-job pdc-a2

echo "Jenkins ready: http://$IP:8080/job/pdc-a2/   login: admin / $PW" | tee ~/jenkins_login.txt

# Part-I: first full training + first deploy, in the background (about 1-1.5 h)
git pull -q || true
sudo env KAGGLE_USERNAME="$KU" KAGGLE_KEY="$KK" DOCKER_USER="$DU" DOCKER_TOKEN="$DT" \
  nohup bash jenkins/bootstrap.sh > ~/bootstrap.log 2>&1 &
echo "Bootstrap started. Follow it with:  tail -f ~/bootstrap.log"
