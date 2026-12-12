"""Download the assigned raw English CSV from the original Kaggle dataset."""
import hashlib
from io import BytesIO
from urllib.request import Request, urlopen
from zipfile import ZipFile
from data import ROOT, RAW_HASH

def main():
    name="UsedCarsSA_Unclean_EN.csv"
    output=ROOT/"data"/name
    if output.exists() and hashlib.sha256(output.read_bytes()).hexdigest()==RAW_HASH:
        print(output)
        return
    url="https://www.kaggle.com/api/v1/datasets/download/turkibintalib/saudi-arabia-used-cars-dataset"
    request=Request(url,headers={"User-Agent":"AI305-course-project/1.0"})
    with urlopen(request,timeout=90) as response, ZipFile(BytesIO(response.read())) as archive:
        data=archive.read(name)
    if hashlib.sha256(data).hexdigest()!=RAW_HASH:
        raise ValueError("Kaggle data differs from the file used for the reported results.")
    output.parent.mkdir(exist_ok=True)
    temp=output.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(output)
    print(output)
if __name__=="__main__":
    main()

