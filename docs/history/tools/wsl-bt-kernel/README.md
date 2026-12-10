# Kali (WSL2) gets this PC's Bluetooth — MediaTek MT6639 / MT7927 (USB 0489:e13a)

Done 2026-12-10. Lets BlueZ tools in `kali-asigint` (bluetoothctl, btmgmt, hcitool, sdptool, btmon, l2ping) drive the
PC's own Bluetooth chip, for the watch work (apps/watch-link) and protocol captures.

Why a kernel: the stock WSL kernel 6.6.87.2 has `BT_HCIBTUSB_MTK` off and no MT6639 support at all. Mainline has it
(drivers/bluetooth/btmtk.c, "ASUS ROG Crosshair X870E Hero" = this board), but Microsoft's 6.18 WSL kernel made
WSL 2.6.3's init crash (mini_init segfault, kernel panic at 0.48 s) and also lacks the btusb table entry.

What works: `patch_mt6639.py` backports the five mainline changes into WSL 6.6.87.2 (VID/PID -> 0x6639 when the chip id
reads 0, firmware name, send only dlmode-0x01 sections, CONNV3 reset path, btusb entry). `build66.sh` builds it with
gcc-14 (gcc-16 defaults to C23 and breaks 6.6), BT/RFCOMM/USB-IP built in, BTF off, the firmware built in, plus a
modules VHDX in WSL's own layout (module tree at the VHD root).

Firmware: not in linux-firmware. It is inside the Windows driver's container
`DriverStore\FileRepository\mtkbtfilter.inf_*\mtkbt.dat` ("MTK-" header, 8 entries of 0x4c bytes: name[48], date[16],
offset u32, size u32). `BT_RAM_CODE_MT6639_2_1_hdr.bin` = offset 0x270, 574,421 bytes, sha256 27c6a385...5079f.
MediaTek's binary: kept out of git, extracted on this PC for this PC.

Result: hci0 "MTK MT6639 #1", firmware loaded in 2.6 s, scans fine, reads the watch's name.

Cost: Docker Desktop does not start on this kernel (engine starts then stops; stock kernel fine; suspect BTF off).
So the default stays the stock kernel. To use Bluetooth in Kali:
  1. rename %USERPROFILE%\.wslconfig.mt6639 -> .wslconfig ; `wsl --shutdown` (stops Docker, Ubuntu, Kali: restart tor by hand)
  2. `"C:\Program Files\usbipd-win\usbipd.exe" attach --wsl --busid 1-11` (Windows loses Bluetooth until detach)
  3. in Kali: dbus-daemon --system --fork; /usr/libexec/bluetooth/bluetoothd & ; hciconfig hci0 up
  4. back: usbipd detach --busid 1-11 ; rename .wslconfig back ; wsl --shutdown ; start Docker Desktop
Kernel files: %USERPROFILE%\wsl-kernel\ (bzImage-6.6-mt6639, modules-6.6-mt6639.vhdx). usbipd-win 5.3.0 installed,
adapter bound (busid 1-11, "Shared").
Follow-up: rebuild with BTF on (HOSTCC=gcc-14 should get past the libbpf error) to see if Docker then starts.
