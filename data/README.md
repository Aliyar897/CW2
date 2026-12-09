# Data

The CW1 parquet datasets are tracked by DVC. After cloning, retrieve their
contents with `dvc pull` after configuring the Azure Blob remote.

```powershell
dvc remote add -d cw2-azure "azure://your-container/cw2"
az login
dvc remote modify --local cw2-azure account_name your-storage-account
dvc push
```

Replace the container, prefix, and storage account locally. DVC uses Azure
DefaultAzureCredential, which can use the Azure CLI login; the DVC Azure plugin
is included in `requirements.txt`. The remote URL can be committed in
`.dvc/config`, while the account name is stored in the local DVC config. Do not
commit access keys or connection strings. Once configured, `dvc pull`
retrieves the parquet files described by the committed `.dvc` pointers.

The current checkout has local DVC cache objects and pointers, but no Azure
remote configured yet. `raw_ref/` is reserved for local references to CW1
source files.
