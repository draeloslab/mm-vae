import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests
from scipy.stats import pearsonr
from scipy.spatial.distance import pdist, squareform
from matplotlib.lines import Line2D
sns.set_style("white")

#import latent variable count matrix with phenotypic extremal projection metric

default_path = "/path/to/ADBXD_HPC_CGMVAE/ADBXD_14mon_HPC_SEED_29_models"

df_vae = pd.read_csv(os.path.join(default_path, "VAE_SEED_29", "latent_space_phenotypic_projection_epoch15000.csv"), index_col=0)
df_cvae = pd.read_csv(os.path.join(default_path, "C-VAE_SEED_29", "latent_space_phenotypic_projection_epoch15000.csv"), index_col=0)
df_gmvae = pd.read_csv(os.path.join(default_path, "GMVAE_SEED_29", "latent_space_phenotypic_projection_epoch15000.csv"), index_col=0)
df_cgmvae = pd.read_csv(os.path.join(default_path, "C-GMVAE_SEED_29", "latent_space_phenotypic_projection_epoch15000.csv"), index_col=0)

def calculate_h2(df): 
    data = df[['LV1', 'LV2', 'LV3', 'LV4', 'LV5', 'LV6', 'LV7', 'LV8', 'LV9', 'LV10','PP', 'Strain', 'subclass', 'cell_type']]
    features = ['LV1', 'LV2', 'LV3', 'LV4', 'LV5', 'LV6', 'LV7', 'LV8', 'LV9', 'LV10','PP']

    h2_list = []
    feature_names = []

    for feat in features:
        formula = f'{feat} ~ 1'
        model = MixedLM.from_formula(formula, groups='Strain', data=data)
        result = model.fit()
        var_g = result.cov_re.iloc[0, 0]   # genetic variance (random‐intercept)
        var_e = result.scale           
        # Compute heritability H² = var_g / (var_g + var_e)
        h2_list.append(var_g / (var_g + var_e))
        feature_names.append(feat)
    h2_df = pd.DataFrame({'feature': feature_names,'heritability_h2': h2_list})
    return h2_df

h2_vae = calculate_h2(df_vae)
h2_cvae = calculate_h2(df_cvae)
h2_gmvae = calculate_h2(df_gmvae)
h2_cgmvae = calculate_h2(df_cgmvae)

features = h2_vae['feature']
num_features = len(features)
x = np.arange(num_features) * 1.2  
width = 0.2 

fig, ax = plt.subplots(figsize=(7, 3))
box_colors = ['#4B0082', '#808000', '#FF69B4', '#000000']

ax.bar(x - 1.5*width, h2_vae['heritability_h2'], width=width, color=box_colors[0], label='VAE')
ax.bar(x - 0.5*width, h2_cvae['heritability_h2'], width=width, color=box_colors[1], label='C-VAE')
ax.bar(x + 0.5*width, h2_gmvae['heritability_h2'], width=width, color=box_colors[2], label='GMVAE')
ax.bar(x + 1.5*width, h2_cgmvae['heritability_h2'], width=width, color=box_colors[3], label='C-GMVAE')

ax.set_xticks(x)
ax.set_xticklabels(features.str.upper(), rotation=0)
ax.set_ylabel('Heritability (H²)')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', linestyle='--', linewidth=0.7)

legend = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.74), frameon=False)
fig.text(0.8, 0.44, 'LV: \nLatent variable')
fig.text(0.8, 0.24, 'PP: \nPhenotypic extremal\nprojection')

plt.tight_layout()
plt.show()

print (h2_cgmvae['heritability_h2'].min())
print (h2_cgmvae['heritability_h2'].max())