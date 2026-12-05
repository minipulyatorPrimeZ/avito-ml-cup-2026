body = "@echo off\r\ntitle vast_watch\r\nset PYTHONIOENCODING=utf-8\r\npython3.10 D:\\avitoTech\\competition\\vast\\vast_watch.py\r\n"
open(r"D:\avitoTech\competition\vast\vast_watch.bat", "wb").write(body.encode("ascii"))
print(body)
