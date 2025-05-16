sudo apt-get update
sudo apt-get install -y git build-essential cmake ninja-build \
    libnvcodec-dev libnvidia-encode1 libnvidia-decode1 \
    python3-dev python3-pip
pip install --upgrade pip setuptools wheel
pip install numpy
