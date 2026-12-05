# Convolutional Neural Network From Scratch in C
# 
# Copyright (C) 2026 Sanskar Rai 
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

#!/bin/sh

set -e

DATASET="cifar-10"
DATA_DIR="data/$DATASET"
ZIP="$DATA_DIR/cifar-10-binary.tar.gz"
URL="https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"

mkdir -p "$DATA_DIR"

if [ ! -f "$ZIP" ]; then
    echo "Downloading CIFAR-10..."

    if command -v curl >/dev/null 2>&1; then
        curl -L "$URL" -o "$ZIP"
    elif command -v wget >/dev/null 2>&1; then
        wget "$URL" -O "$ZIP"
    else
        echo "Error: curl or wget is required."
        exit 1
    fi
else
    echo "CIFAR-10 archive already exists, skipping download."
fi

echo "Extracting CIFAR-10..."

tar -xzf "$ZIP" -C "$DATA_DIR" --strip-components=1

echo "CIFAR-10 downloaded successfully!"