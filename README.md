<h1 align="center">scFANCL</h1>

<h3 align="center">Dual Contrastive Learning with False-negative Correction at the Cell Level for Single-cell RNA-seq Clustering</h3>

<p align="center"><a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a></p>

<p align="center"><em>Learn robust cell representations for single-cell RNA-seq clustering by reducing false-negative pairs during contrastive learning.</em></p>

<p align="center">
  <a href="environment.yml"><img alt="Python 3.7" src="https://img.shields.io/badge/python-3.7-blue"></a>
  <a href="environment.yml"><img alt="CUDA 12.2" src="https://img.shields.io/badge/CUDA-12.2-green"></a>
</p>

## 🧬 Model overview

scFANCL (Dual Contrastive Learning with False-negative Correction at the Cell Level) is a deep clustering framework for single-cell RNA sequencing data. Single-cell RNA-seq data are characterized by high dimensionality, sparsity, and noise, which make cell clustering challenging.

In conventional dual contrastive learning, augmented views of the same cell are treated as positive pairs, while other cells are generally treated as negative pairs. This can introduce false negatives when cells of the same type are pushed apart in the embedding space.

To address this limitation, scFANCL applies a similarity-based threshold to identify and mitigate potential false-negative pairs, preserving intra-cluster consistency while enhancing inter-cluster separation.

<p align="center">
  <img width="100%" alt="scFANCL framework" src="https://github.com/user-attachments/assets/da86e61a-34a4-4c1c-b021-b8b2c7991a3d">
</p>

## 📊 Clustering performance

Clustering performance across datasets, evaluated over 10 consecutive runs using ACC, NMI, and ARI. The best result for each dataset is **bolded**.

| Dataset | scFANCL (ACC/NMI/ARI) | Seurat (ACC/NMI/ARI) | scDCCA (ACC/NMI/ARI) | ScCCL (ACC/NMI/ARI) | JojoSCL (ACC/NMI/ARI) | IGCLAPS (ACC/NMI/ARI) |
| --- | --- | --- | --- | --- | --- | --- |
| **10X PBMC** | **0.8345/0.7868/0.7822** | 0.7717/0.7496/0.7242 | 0.7956/0.7322/0.7455 | 0.8327/0.7864/0.7820 | 0.8326/0.7856/0.7819 | 0.8020/0.7781/0.7689 |
| **Klein** | **0.9447/0.8535/0.888** | 0.8362/0.7709/0.8349 | 0.8887/0.8515/0.8304 | 0.8344/0.7827/0.7872 | 0.8312/0.7844/0.7797 | 0.7481/0.6628/0.6243 |
| **Camp1** | **0.9272/0.8852/0.8679** | 0.7245/0.7591/0.6817 | 0.7956/0.7956/0.7455 | 0.8263/0.8516/0.7953 | 0.8668/0.8147/0.8654 | 0.5464/0.6869/0.4814 |
| **Adam** | **0.9645/0.9053/0.9246** | 0.7002/0.7192/0.6749 | 0.7001/0.6751/0.5759 | 0.9620/0.9018/0.9193 | 0.9620/0.9012/0.9200 | 0.7947/0.8078/0.7382 |
| **Melanoma** | **0.7391/0.6663/0.6565** | 0.5493/0.532/0.3628 | 0.5254/0.4926/0.3632 | 0.7113/0.6599/0.6092 | 0.7173/0.6661/0.6164 | 0.6549/0.6628/0.5625 |
| **Chen** | **0.7685/0.7081/0.6518** | 0.49/0.69/0.58 | 0.6340/0.6633/0.6437 | 0.7048/0.6856/0.5932 | 0.5892/0.6824/0.6989 | 0.6500/0.7002/0.7319 |
| **HNSCC** | **0.7586/0.7521/0.7974** | 0.3943/0.5499/0.444 | 0.6082/0.6571/0.6750 | 0.6632/0.7467/0.6945 | 0.6916/0.7308/0.6793 | 0.7286/0.6917/0.7103 |

## 🗃️ Data

The datasets used in this study are listed below. Click a dataset name to access its source page.

<table>
  <tr>
    <td><a href="https://www.10xgenomics.com/resources/datasets/3-k-pb-m-cs-from-a-healthy-donor-1-standard-1-1-0">10X PBMC</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE67835">Darmanis</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81252">Camp1</a></td>
  </tr>
  <tr>
    <td><a href="https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-5061">Segerstolpe</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65525">Klein</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE94333">Adam</a></td>
  </tr>
  <tr>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978">Melanoma</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133">Baron</a></td>
    <td><a href="https://singlecell.broadinstitute.org/single_cell/study/SCP345">Slyper</a></td>
  </tr>
  <tr>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87544">Chen</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124952">Bhattacherjee</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE189120">Ghanem</a></td>
  </tr>
  <tr>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE127465">Zilionis</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE181919">HNSCC</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135133">Orozco</a></td>
  </tr>
</table>

## 🧰 Input format

The model supports `.h5`, `.mat`, and `.h5ad` file formats. For new data, provide a raw gene–cell expression matrix and cell-type annotations. Unless unavoidable, the **h5ad** format is recommended.

| Format | Expression matrix | Reference labels |
| --- | --- | --- |
| `.h5ad` | `adata.X` | `adata.obs["cell_type"]` |
| `.h5` | `X` | `Y` |
| `.mat` | `feature` | `label` |

During training, scFANCL uses the `cell_type` column in `obs` from the h5ad file. The learned embeddings are returned in `result["features"]`, which can be saved in `.obsm` for downstream analysis.

For `.h5` and `.mat` inputs, add the dataset name (without its extension) to the corresponding `h5_datasets` or `mat_datasets` list in `main.py`. No additional registration is required for h5ad files.

## 📦 Installation

Experiments were conducted with Python 3.7 and CUDA 12.2 (GPU). Create and activate the Conda environment using `environment.yml`.

```bash
git clone https://github.com/longinus99/scFANCL.git
cd scFANCL
conda env create -f environment.yml
conda activate scFANCL
```

## 🚀 Training scFANCL

Set the dataset path in `main.py` to the directory containing your data. Then run the training script from the `model/` directory.

```bash
cd model
python main.py --name 10X_PBMC
```

Replace `10X_PBMC` with your dataset name without the extension.

## ⚙️ Recommended hyperparameters

Training and model configuration are managed in `config.py`. The main parameters include:

| Parameter | Description | Default |
| --- | --- | --- |
| `--name` | Dataset name | `10X_PBMC` |
| `--cuda` | CUDA device index | `0` |
| `--epoch` | Number of training epochs | `200` |
| `--dropout` | Dropout rate | `0.9` |
| `--temperature` | Temperature for instance-level contrastive learning | `0.07` |
| `--select_gene` | Number of genes to select | Configurable |

Larger batch sizes tend to improve training stability for contrastive learning.

## 📖 Citation

If you find **scFANCL** useful in your research, please cite the following work:

```bibtex
@article{choi2026scfancl,
  title={scFANCL: Dual contrastive learning with false-negative correction at cell level for single-cell RNA-seq clustering},
  author={Choi, Gunho and Oh, Minsik},
  journal={BMC genomics},
  year={2026},
  publisher={Springer}
}
```

## 📄 License

This project is licensed under the [MIT License](LICENSE).
