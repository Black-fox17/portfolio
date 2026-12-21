wsl --shutdown
@"
select vdisk file="C:\Users\owner\AppData\Local\wsl\{b9c3aad6-b08e-4853-a6fc-5118110a746d}\ext4.vhdx"
attach vdisk readonly
compact vdisk
detach vdisk
exit
"@ | diskpart