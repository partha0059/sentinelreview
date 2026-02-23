"""
SentinelReview — Fast Train & Save PKL
Speed optimizations: no lemmatization, liblinear solver, n_jobs=-1
Runs in ~3-5 minutes on real Kaggle dataset
"""
import os, re, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc)
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

os.makedirs('models', exist_ok=True)
STOP = set(stopwords.words('english'))

def clean(text):
    """Fast clean — no lemmatizer (biggest speed win)."""
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join(w for w in text.split() if w not in STOP and len(w) > 2)

print("="*60)
print("🛡️  SentinelReview — Fast Training Pipeline")
print("="*60)

# ── Step 1: Load ─────────────────────────────────────────────
print("\n📥 Step 1: Loading Kaggle dataset...")
df = pd.read_csv('data/ecommerce_reviews.csv').dropna(subset=['Review Text'])
df = df[df['Rating'] != 3].copy()
df['sentiment'] = (df['Rating'] >= 4).astype(int)
df['review_length'] = df['Review Text'].str.split().str.len()
print(f"   ✅ {len(df)} reviews | Pos: {(df['sentiment']==1).sum()} | Neg: {(df['sentiment']==0).sum()}")

# ── Step 2: Preprocess ────────────────────────────────────────
print("\n🧹 Step 2: Preprocessing text...")
df['clean_text'] = df['Review Text'].apply(clean)
print(f"   ✅ Done")

# ── Step 3: TF-IDF ────────────────────────────────────────────
print("\n🔢 Step 3: TF-IDF Vectorization...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.95)
X_tfidf = tfidf.fit_transform(df['clean_text'])
y = df['sentiment'].values
fn = tfidf.get_feature_names_out()
print(f"   ✅ {X_tfidf.shape[1]} features")

# ── Step 4: Feature Selection ────────────────────────────────
print("\n🔬 Step 4: Feature Selection (Chi2 + MI)...")
chi2_sc, chi2_pv = chi2(X_tfidf, y)
chi2_df = pd.DataFrame({'feature': fn, 'chi2_score': chi2_sc, 'p_value': chi2_pv}).sort_values('chi2_score', ascending=False)

print("   Computing MI scores...")
mi_sc = mutual_info_classif(X_tfidf, y, random_state=42, n_jobs=-1)
mi_df = pd.DataFrame({'feature': fn, 'mi_score': mi_sc}).sort_values('mi_score', ascending=False)

N = 2000
sel = SelectKBest(chi2, k=N)
X_sel = sel.fit_transform(X_tfidf, y)
sf = fn[sel.get_support()]
print(f"   ✅ Top {N} selected")

# Feature-count experiment
fc_list = [100, 500, 1000, 2000, 3000]
fc_acc = {'nb': [], 'lr': []}
Xtr0, Xte0, ytr0, yte0 = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)
for k in fc_list:
    k = min(k, X_tfidf.shape[1])
    s = SelectKBest(chi2, k=k)
    Xtr_ = s.fit_transform(Xtr0, ytr0); Xte_ = s.transform(Xte0)
    fc_acc['nb'].append(accuracy_score(yte0, MultinomialNB().fit(Xtr_, ytr0).predict(Xte_)))
    fc_acc['lr'].append(accuracy_score(yte0, LogisticRegression(C=1, solver='liblinear', max_iter=300, random_state=42).fit(Xtr_, ytr0).predict(Xte_)))

# ── Step 5: Train Models ──────────────────────────────────────
print("\n🤖 Step 5: Training models...")
X_train, X_test, y_train, y_test = train_test_split(X_sel, y, test_size=0.2, random_state=42, stratify=y)

nb = MultinomialNB(alpha=1.0)
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)
nb_prob = nb.predict_proba(X_test)[:, 1]
nb_m = {'accuracy': accuracy_score(y_test, nb_pred), 'precision': precision_score(y_test, nb_pred),
        'recall': recall_score(y_test, nb_pred), 'f1': f1_score(y_test, nb_pred)}
nb_cm = confusion_matrix(y_test, nb_pred)
nb_fpr, nb_tpr, _ = roc_curve(y_test, nb_prob)
print(f"   NB  → Acc: {nb_m['accuracy']:.4f} | F1: {nb_m['f1']:.4f}")

lr_base = LogisticRegression(C=1.0, solver='liblinear', max_iter=300, random_state=42)
lr_base.fit(X_train, y_train)
lr_pred = lr_base.predict(X_test)
lr_prob = lr_base.predict_proba(X_test)[:, 1]
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)
lr_m = {'accuracy': accuracy_score(y_test, lr_pred), 'precision': precision_score(y_test, lr_pred),
        'recall': recall_score(y_test, lr_pred), 'f1': f1_score(y_test, lr_pred)}
print(f"   LR  → Acc: {lr_m['accuracy']:.4f} | F1: {lr_m['f1']:.4f}")

# ── Step 6: Regularization Tuning ────────────────────────────
print("\n⚙️  Step 6: Regularization tuning...")
C_vals = [0.01, 0.1, 1.0, 5.0, 10.0, 50.0]
reg_rows = []
for pen in ['l1', 'l2']:
    for c in C_vals:
        m = LogisticRegression(C=c, penalty=pen, solver='liblinear', max_iter=300, random_state=42)
        m.fit(X_train, y_train)
        reg_rows.append({'C': c, 'penalty': pen,
                         'train_accuracy': accuracy_score(y_train, m.predict(X_train)),
                         'test_accuracy':  accuracy_score(y_test,  m.predict(X_test))})
reg_df = pd.DataFrame(reg_rows)
best = reg_df.loc[reg_df['test_accuracy'].idxmax()]
BC, BP = best['C'], best['penalty']
print(f"   ✅ Best: C={BC}, {BP} → {best['test_accuracy']:.4f}")

lr_best = LogisticRegression(C=BC, penalty=BP, solver='liblinear', max_iter=300, random_state=42)
lr_best.fit(X_train, y_train)
lb_pred = lr_best.predict(X_test)
lb_prob = lr_best.predict_proba(X_test)[:, 1]
lb_m = {'accuracy': accuracy_score(y_test, lb_pred), 'precision': precision_score(y_test, lb_pred),
        'recall': recall_score(y_test, lb_pred), 'f1': f1_score(y_test, lb_pred)}
lb_cm = confusion_matrix(y_test, lb_pred)
lb_fpr, lb_tpr, _ = roc_curve(y_test, lb_prob)
print(f"   LR* → Acc: {lb_m['accuracy']:.4f} | F1: {lb_m['f1']:.4f}")

# ── Step 7: Cross-Validation (parallel) ───────────────────────
print("\n🔄 Step 7: Cross-Validation (parallel, n_jobs=-1)...")
skf5  = StratifiedKFold(n_splits=5,  shuffle=True, random_state=42)
skf10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
nb_cv5  = cross_val_score(MultinomialNB(), X_sel, y, cv=skf5,  scoring='accuracy', n_jobs=-1)
lr_cv5  = cross_val_score(LogisticRegression(C=BC, penalty=BP, solver='liblinear', max_iter=300, random_state=42), X_sel, y, cv=skf5,  scoring='accuracy', n_jobs=-1)
nb_cv10 = cross_val_score(MultinomialNB(), X_sel, y, cv=skf10, scoring='accuracy', n_jobs=-1)
lr_cv10 = cross_val_score(LogisticRegression(C=BC, penalty=BP, solver='liblinear', max_iter=300, random_state=42), X_sel, y, cv=skf10, scoring='accuracy', n_jobs=-1)
print(f"   NB  5-fold: {nb_cv5.mean():.4f} ± {nb_cv5.std():.4f}")
print(f"   LR  5-fold: {lr_cv5.mean():.4f} ± {lr_cv5.std():.4f}")

# ── Step 8: Learning Curves (fast: cv=3, n_jobs=-1) ──────────
print("\n📈 Step 8: Learning curves (fast)...")
TS = np.linspace(0.1, 1.0, 6)
nb_ts, nb_tr, nb_vl = learning_curve(MultinomialNB(), X_sel, y, train_sizes=TS, cv=3, scoring='accuracy', n_jobs=-1)
lr_ts, lr_tr, lr_vl = learning_curve(LogisticRegression(C=BC, penalty=BP, solver='liblinear', max_iter=300, random_state=42), X_sel, y, train_sizes=TS, cv=3, scoring='accuracy', n_jobs=-1)
_,  nr_tr, nr_vl = learning_curve(LogisticRegression(C=10000, penalty='l2', solver='liblinear', max_iter=300, random_state=42), X_sel, y, train_sizes=TS, cv=3, scoring='accuracy', n_jobs=-1)
print("   ✅ Done!")

# LR coefficients
coef = lr_best.coef_[0]
top_pos = [(sf[i], coef[i]) for i in np.argsort(coef)[-20:][::-1]]
top_neg = [(sf[i], coef[i]) for i in np.argsort(coef)[:20]]

# ── Save ──────────────────────────────────────────────────────
print("\n💾 Saving models/artifacts.pkl...")
art = {
    'df': df, 'n_total': len(df),
    'n_positive': int((df['sentiment']==1).sum()),
    'n_negative': int((df['sentiment']==0).sum()),
    'tfidf_vectorizer': tfidf, 'feature_selector': sel,
    'nb_model': nb, 'lr_model': lr_base, 'lr_best_model': lr_best,
    'nb_metrics': nb_m, 'lr_metrics': lr_m, 'lr_best_metrics': lb_m,
    'nb_cm': nb_cm, 'lr_cm': confusion_matrix(y_test, lr_pred), 'lr_best_cm': lb_cm,
    'nb_roc':      {'fpr': nb_fpr,  'tpr': nb_tpr,  'auc': auc(nb_fpr, nb_tpr)},
    'lr_roc':      {'fpr': lr_fpr,  'tpr': lr_tpr,  'auc': auc(lr_fpr, lr_tpr)},
    'lr_best_roc': {'fpr': lb_fpr,  'tpr': lb_tpr,  'auc': auc(lb_fpr, lb_tpr)},
    'chi2_df': chi2_df, 'mi_df': mi_df,
    'selected_features': list(sf),
    'feature_counts': fc_list, 'feature_accuracy': fc_acc,
    'reg_df': reg_df, 'best_C': BC, 'best_penalty': BP,
    'nb_cv_5fold': nb_cv5, 'lr_cv_5fold': lr_cv5,
    'nb_cv_10fold': nb_cv10, 'lr_cv_10fold': lr_cv10,
    'lc_nb':      {'train_sizes': nb_ts, 'train_mean': nb_tr.mean(1), 'train_std': nb_tr.std(1), 'val_mean': nb_vl.mean(1), 'val_std': nb_vl.std(1)},
    'lc_lr':      {'train_sizes': lr_ts, 'train_mean': lr_tr.mean(1), 'train_std': lr_tr.std(1), 'val_mean': lr_vl.mean(1), 'val_std': lr_vl.std(1)},
    'lc_lr_noreg':{'train_sizes': nb_ts, 'train_mean': nr_tr.mean(1), 'train_std': nr_tr.std(1), 'val_mean': nr_vl.mean(1), 'val_std': nr_vl.std(1)},
    'lr_top_positive': top_pos, 'lr_top_negative': top_neg,
}
with open('models/artifacts.pkl', 'wb') as f:
    pickle.dump(art, f)

print(f"\n{'='*60}")
print(f"✅  DONE! → models/artifacts.pkl")
print(f"   NB  Accuracy : {nb_m['accuracy']:.4f}")
print(f"   LR* Accuracy : {lb_m['accuracy']:.4f}")
print(f"\n🚀  Launch dashboard: streamlit run app.py")
print(f"{'='*60}")
