## Environment

- tqdm==4.59.0
- numpy==1.20.1
- scikit-learn==0.24.1
- scipy==1.6.2
- torch==1.9.0

## Before Experiments

Preprocess the datasets.
```shell
python process_icews.py
python process_gdelt.py 
```

## Run the Experiments

```shell
python main.py --dataset ICEWS14 --model TeriRot-ConvE --rank 1200 --reshape [40,60] --kernel_size [5,5] --emb_reg 1e-3 --time_reg 1e-1 --valid_freq 5 --max_epoch 200 --learning_rate 0.1 --batch_size 1000  --cycle 120 --gpu 0

python main.py --dataset ICEWS05-15 --model TeriRot-Attention --rank 1200 --reshape [128,128] --emb_reg 1e-3 --time_reg 1e-1 --valid_freq 5 --max_epoch 200 --learning_rate 0.1 --batch_size 1000  --cycle 1440 --gpu 0

python main.py --dataset gdelt --model TeriRot-ConvR --rank 1500 --reshape [50,60] --kernel_size [7,7] --emb_reg 1e-3 --time_reg 1e-1 --valid_freq 5 --max_epoch 200 --learning_rate 0.1 --batch_size 1000  --cycle 120 --gpu 0
```


## Acknowledge
TeriRot is based on TLT-KGE: https://github.com/zhangfw123/TLT-KGE.
