"""Real PyTorch Forecasting TFT with held-out final 30 days."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT/'models/tft.ckpt'
def prepare(df):
    df=df.copy()
    for c in ['sku','dc','category']: df[c]=df[c].astype(str)
    return df
def train(full=False,epochs=3):
    import torch
    from lightning.pytorch import Trainer,seed_everything
    from pytorch_forecasting import TimeSeriesDataSet,TemporalFusionTransformer
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss
    from generate_data import panel
    seed_everything(42,workers=True)
    # Laptop mode trains a subset; unknown SKU/DC categories encoded explicitly.
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    df=prepare(panel(520 if full else 12,50 if full else 3).query('time_idx < 390'))
    ds=TimeSeriesDataSet(df.query('time_idx < 360'),time_idx='time_idx',target='sales',group_ids=['sku','dc'],max_encoder_length=60,max_prediction_length=30,static_categoricals=['sku','dc','category'],time_varying_known_reals=['time_idx','price','promo','holiday'],time_varying_unknown_reals=['sales','inventory','competitor','search','inflation'],categorical_encoders={c:NaNLabelEncoder(add_nan=True) for c in ['sku','dc','category','__group_id__sku','__group_id__dc']},target_normalizer=GroupNormalizer(groups=['sku','dc']),add_relative_time_idx=True,add_target_scales=True,add_encoder_length=True)
    val=TimeSeriesDataSet.from_dataset(ds,df,predict=True,stop_randomization=True)
    model=TemporalFusionTransformer.from_dataset(ds,learning_rate=.003,hidden_size=16,attention_head_size=2,hidden_continuous_size=8,output_size=3,loss=QuantileLoss(quantiles=[.1,.5,.9]),log_interval=-1)
    trainer=Trainer(max_epochs=epochs,accelerator='cpu',gradient_clip_val=.1,logger=False,enable_checkpointing=False)
    trainer.fit(model,ds.to_dataloader(train=True,batch_size=64,num_workers=0),val.to_dataloader(train=False,batch_size=64,num_workers=0))
    trainer.save_checkpoint(str(CHECKPOINT))
def predict(hist,future,interpret=False):
    import pandas as pd
    from pytorch_forecasting import TemporalFusionTransformer,TimeSeriesDataSet
    from generate_data import series
    if not CHECKPOINT.exists(): raise RuntimeError('Train TFT first: python train_model.py')
    model=TemporalFusionTransformer.load_from_checkpoint(str(CHECKPOINT),map_location='cpu',weights_only=False)
    # Decoder uses only features known ahead; placeholders do not reveal future actuals.
    h=len(future); df=series(hist.sku.iloc[0],hist.dc.iloc[0]); future=df.iloc[len(hist):len(hist)+30].copy()
    for c in ['sales','inventory','competitor','search','inflation']: future[c]=hist[c].iloc[-1]
    data=prepare(pd.concat([hist.tail(60),future]))
    ds=TimeSeriesDataSet.from_parameters(model.dataset_parameters,data,predict=True,stop_randomization=True)
    loader=ds.to_dataloader(train=False,batch_size=1,num_workers=0)
    if interpret:
        raw=model.predict(loader,mode='raw',return_x=True,trainer_kwargs={'accelerator':'cpu'})
        result=model.interpret_output(raw.output,reduction='sum')
        payload = {k: v.detach().cpu().tolist() for k, v in result.items()
                   if hasattr(v, 'detach')}
        payload['feature_names'] = {
            'static_variables': list(model.static_variables),
            'encoder_variables': list(model.encoder_variables),
            'decoder_variables': list(model.decoder_variables),
        }
        return payload
    return model.predict(loader,mode='quantiles',trainer_kwargs={'accelerator':'cpu'}).detach().cpu().numpy()[0,:h,:]
