# RIDRec

![model](./materials/model2.png)

## Overview
We revisit semantics-enhanced sequential recommendation by introducing an information-theoretic analysis, which decomposes next-item predictive information into three components: shared information, semantic-unique information, and collaborative-unique information.
Each component plays a distinct role as predictive evidence and contributes differently to user preference modeling. 
Guided by this analysis, we propose **RIDRec**, a novel role-aware sequential recommendation framework. 
RIDRec learns three role-specialized representations separately through alignment and separation constraints, each independently modeling user preferences, which preserves role distinctiveness and prevents information leakage across roles. 
Furthermore, RIDRec employs a role-aware fusion mechanism that adaptively combines the three role-specific representations based on their relevance to the current user context.  

## Quick Start

Train the model


```sh
nohup python -u train.py --data toys --random_seed 22 --model_type RIDRec --cuda 0 > ./log/toys_SASRec_RIDRec 2>&1 & 
nohup python -u train.py --data beauty --random_seed 22 --model_type RIDRec --cuda 0 > ./log/beauty_SASRec_RIDRec 2>&1 &
nohup python -u train.py --data sports --random_seed 22 --model_type RIDRec --cuda 0 > ./log/sports_SASRec_RIDRec 2>&1 &
nohup python -u train.py --data yelp --random_seed 22 --model_type RIDRec --cuda 0 > ./log/yelp_SASRec_RIDRec 2>&1 &
```