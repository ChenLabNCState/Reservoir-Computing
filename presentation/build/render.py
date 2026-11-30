import sys, subprocess, fitz, os
pp=sys.argv[1]; out=sys.argv[2]
subprocess.run([r"C:\Program Files\LibreOffice\program\soffice.exe","--headless","--convert-to","pdf","--outdir",os.path.dirname(os.path.abspath(pp)),pp],check=True,capture_output=True)
pdf=os.path.splitext(pp)[0]+".pdf"; d=fitz.open(pdf)
for i,pg in enumerate(d):
    if len(sys.argv)>3 and str(i+1) not in sys.argv[3].split(","): continue
    pg.get_pixmap(dpi=110).save(f"{out}-{i+1:02d}.png"); print(os.path.abspath(f"{out}-{i+1:02d}.png"))
