import shutil
import os

root_dir = r"c:\Users\ELCOT\Downloads\attachments\resnet_unet_optic_disc_cup_fixed\resnet_unet_optic_disc_cup_fixed"
base_dir = "resnet_unet_optic_disc_cup_fixed"
zip_correct_path = r"c:\Users\ELCOT\Downloads\attachments\resnet_unet_optic_disc_cup_fixed_repack"

shutil.make_archive(zip_correct_path, 'zip', root_dir=root_dir, base_dir=base_dir)

print("Created zip:", zip_correct_path + ".zip")
