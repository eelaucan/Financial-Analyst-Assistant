#%% cleaning the dataset
import pandas as pd
import numpy as np

df = pd.read_excel('combined_dataset.xlsx')

df_numeric = df.apply(lambda col: pd.to_numeric(col, errors='coerce'))
df_numeric = df.select_dtypes(include=[np.number])

variances = df_numeric.var()
zero_var_cols = variances[variances == 0].index
print("columns with no correlation:", list(zero_var_cols))

df_reduced = df_numeric.drop(columns=zero_var_cols)
corr = df_reduced.corr().abs()

threshold = 0.80
max_corr = corr.where(~np.eye(len(corr),dtype=bool)).max()
low_corr_cols = max_corr[max_corr < threshold].index
print(f"columns with all pairwise corr < {threshold}:", list(low_corr_cols))

df_clean = df_reduced.drop(columns=low_corr_cols)

zero_var_cols = [
    'KAYNAKLAR',
    'Sürdürülen Faaliyetler',
    'DURDURULAN FAALİYETLER',
    'Dönem Kar/Zararının Dağılımı'
]

low_corr_cols = [
    '  Müşteri Sözleşmelerinden Doğan Varlıklar', '  Canlı Varlıklar', 
    '  Yatırım Amaçlı Gayrimenkuller', '  Diğer Finansal Yükümlülükler', '  Müşteri Söz. Doğan Yük.', 
    '  Devlet Teşvik ve Yardımları', '  Ertelenmiş Gelirler (Müşteri Söz.Doğan Yük. Dış.Kal.)', 
    '  Çalışanlara Sağlanan Faydalara İliş.Karş.', '  Ödenmiş Sermaye', '  Karşılıklı İştirak Sermayesi Düzeltmesi (-)', 
    '  Hisse Senedi İhraç Primleri', '  Değer Artış Fonları', '  Yabancı Para Çevrim Farkları', 'Ticari Faaliyetlerden Diğer Kar (Zarar)', 
    'Finans Sektörü Faaliyetlerinden Diğer Kar (Zarar)', 'Diğer Gelir ve Giderler', 'Faaliyet Karı Öncesi Diğer Gelir ve Giderler', 
    '  Yatırım Faaliyetlerinden Giderler (-)', '  Diğer Vergi Geliri (Gideri)', 'Durdurulan Faaliyetler Vergi Sonrası Dönem Karı (Zararı)', 
    'Hisse Başına Kazanç', 'Sürdürülen Faaliyetlerden Hisse Başına Kazanç', 'Amortisman Giderleri', 'Sermaye Artırımı', ' Diğer Nakit Girişi/Çıkışı', 
    'Diğer Nakit ve Nakit Benzerlerindeki Artış'
]

cols_to_remove = zero_var_cols + low_corr_cols
df_clean = df.drop(columns=cols_to_remove, errors='ignore')
print("remaining columns check:", df_clean.columns.tolist())

numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
mask_empty_or_zero_quarters = (
    df_clean['Period'].isin(['3 Aylık', '6 Aylık', '9 Aylık'])
    & (
        df_clean[numeric_cols].isna().all(axis=1)
        | df_clean[numeric_cols].eq(0).all(axis=1)
    )
)
df_clean = df_clean.loc[~mask_empty_or_zero_quarters].reset_index(drop=True)
print("after dropping empty/zero quarters:", df_clean.shape)

# %%
df_clean.to_excel('final_cleaned_dataset.xlsx', index=False)
print("saved final_cleaned_dataset.xlsx")

# %%
