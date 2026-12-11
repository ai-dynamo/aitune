#!/bin/bash

set -euox pipefail

name="bench"

python start.py --name $name --backend-cfg-name 4_buckets --batch-size 2
python start.py --name $name --backend-cfg-name 4_buckets --batch-size 4
python start.py --name $name --backend-cfg-name 4_buckets --batch-size 8
python start.py --name $name --backend-cfg-name 4_buckets --batch-size 16
python start.py --name $name --backend-cfg-name 4_buckets --batch-size 32

python start.py --name $name --backend-cfg-name 8_buckets --batch-size 2
python start.py --name $name --backend-cfg-name 8_buckets --batch-size 4
python start.py --name $name --backend-cfg-name 8_buckets --batch-size 8
python start.py --name $name --backend-cfg-name 8_buckets --batch-size 16
python start.py --name $name --backend-cfg-name 8_buckets --batch-size 32

python start.py --name $name --backend-cfg-name 16_buckets --batch-size 2
python start.py --name $name --backend-cfg-name 16_buckets --batch-size 4
python start.py --name $name --backend-cfg-name 16_buckets --batch-size 8
python start.py --name $name --backend-cfg-name 16_buckets --batch-size 16
python start.py --name $name --backend-cfg-name 16_buckets --batch-size 32