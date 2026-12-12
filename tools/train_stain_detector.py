"""Retrain pathology/stain_detector.json (Pap vs H&E colour classifier).

Usage: python tools/train_stain_detector.py SIPAKMED_DIR PCAM_GRID_JPG OUTPUT_JSON
Requires scikit-learn (training only; the app itself does not need it).
"""
import glob,json,sys,numpy as np,cv2
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict,StratifiedKFold
def feats(rgb):
    rgb=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV); h=hsv[:,:,0];s=hsv[:,:,1];v=hsv[:,:,2]
    m=(s>25)&(v<235)
    if m.sum()<30: m=np.ones_like(m,bool)
    hist=np.bincount((h[m]//10).astype(int),minlength=18)[:18]/m.sum()
    return np.concatenate([hist,[m.mean(),s[m].mean()/255,v[m].mean()/255,v.mean()/255]])
X=[];y=[]
for f in sorted(glob.glob(sys.argv[1]+"/Test/*/*.bmp")): X.append(feats(np.array(Image.open(f).convert("RGB"))));y.append(0)
g=np.array(Image.open(sys.argv[2]).convert("RGB"))
for r in range(4):
    for c in range(16):
        t=np.ascontiguousarray(g[r*100+2:r*100+98,c*100+2:c*100+98])
        for k in range(4): X.append(feats(np.rot90(t,k).copy()));y.append(1)   # rotations: same stain, keeps classes balanced-ish
X=np.array(X);y=np.array(y)
groups=np.r_[np.arange((y==0).sum()),np.repeat(np.arange(64)+10000,4)]
from sklearn.model_selection import GroupKFold
clf=LogisticRegression(C=3,class_weight="balanced",max_iter=5000)
p=cross_val_predict(clf,X,y,cv=GroupKFold(5),groups=groups,method="predict_proba")[:,1]
pr=(p>0.5).astype(int)
print("5-fold CV (grouped): Pap correct %.1f%%, H&E correct %.1f%%"%((pr[y==0]==0).mean()*100,(pr[y==1]==1).mean()*100))
clf.fit(X,y)
json.dump({"coef":clf.coef_[0].round(6).tolist(),"intercept":float(clf.intercept_[0]),
 "features":"18-bin OpenCV hue histogram over stained pixels (S>25,V<235) + stained fraction + mean S + mean V (stained) + mean V (all), image resized to 96x96",
 "trained_on":"500 SIPaKMeD test cell crops (Pap) vs 64 PatchCamelyon tiles x4 rotations (H&E)"},open(sys.argv[3],"w"),indent=1)
print("saved")
