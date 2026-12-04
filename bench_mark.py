from src.ai_based_method import stegano_gan
from src.evaluation import utils
from PIL import Image
from os import listdir
from os.path import splitext, join
from math import sqrt

def redim(secret_img, cover_w, cover_h, ratio):
    sw, sh = secret_img.size
    target_pixels = (cover_w * cover_h) / ratio
    scale = sqrt(target_pixels / (sw * sh))
    new_w = max(1, round(sw * scale))
    new_h = max(1, round(sh * scale))
    return secret_img.resize((new_w, new_h), Image.LANCZOS)


def bench(tools, gan, FILE, SECRET_LIST, COVER_LIST, MODE, NB_IMAGE):
    scores_cover, scores_stego = [], []
    spam_cover, spam_stego = [], []
    crm_cover, crm_stego = [], []

    stats_stegano = {
        "mean_psnr_stego" : 0,
        "mean_ssim_stego" : 0,
        "mean_psnr_extract" : 0,
        "mean_ssim_extract" : 0,
        "mean_bit_acc_extract" : 0,
        "mean_rs_bpp_extract" : 0,
    }
    actual = 0
    
    for i in range(NB_IMAGE):
        cover_name = COVER_LIST[i]
        cover_path = join(cover_name)
        cover_img = Image.open(FILE + "/cover/" + cover_path).convert("RGB")
        cover_w, cover_h = cover_img.size

        stego_out_name, _ = splitext(cover_name)
        stego_out_name += '_stego.png'

        secret_name = SECRET_LIST[i]
        secret_path = join(secret_name)
        secret_img = Image.open(FILE + "/secret/" + secret_path).convert("RGB")

        secret_redim_img = redim(secret_img, cover_w, cover_h, MODE[D - 1])

        stego_img, infos = gan.hide_adaptive(cover_img, secret_redim_img, cover_h, cover_w, filename = stego_out_name)
        print("Tour : ", i, " / ", NB_IMAGE)
        if stego_img == None:
            print("refus")
            continue
        actual += 1

        extracted_img = gan.extract_image(stego_img, infos)

        stats_stegano["mean_psnr_stego"] += tools.psnr(cover_img, stego_img)
        stats_stegano["mean_ssim_stego"] += tools.ssim(cover_img, stego_img)

        stats_stegano["mean_psnr_extract"] += tools.psnr(secret_redim_img, extracted_img)
        stats_stegano["mean_ssim_extract"] += tools.ssim(secret_redim_img, extracted_img)
        stats_stegano["mean_bit_acc_extract"] += tools.bit_accuracy(secret_redim_img, extracted_img)
        stats_stegano["mean_rs_bpp_extract"] += tools.rs_bpp(secret_redim_img, extracted_img, D)

        scores_cover.append(tools.score_steg(cover_img))
        scores_stego.append(tools.score_steg(stego_img))
        spam_cover.append(tools.features_spam(cover_img))
        spam_stego.append(tools.features_spam(stego_img))
        crm_cover.append(tools.features_crm(cover_img))
        crm_stego.append(tools.features_crm(stego_img))



    print("Nb image : ", actual)
    if actual > 0:
        for cle in stats_stegano:
            stats_stegano[cle] /= actual
            print(cle, " : ", stats_stegano[cle])
        tools.auroc(scores_cover, scores_stego,
                    spam_cover, spam_stego,
                    crm_cover, crm_stego)

tools = utils.Utils()

D = 6
FILE = "./assets/images/"
SECRET_LIST = sorted(listdir(FILE + "/secret"))
COVER_LIST = sorted(listdir(FILE + "/cover"))
MODE = [-1, 8.5, 6, 4.5, 3.5, 3.3]
WSME_MODE = [-1, 100, 20.0, 4.7, 0.9, 0.2]
NB_IMAGE = 50

gan = stegano_gan.Stegano_gan(D = D, not_train = True, max_epoch = 70, wmse = WSME_MODE[D - 1])

# cover = Image.open(FILE + "/cover/" + COVER_LIST[0]).convert("RGB")
# secret = Image.open(FILE + "/secret/" + SECRET_LIST[0]).convert("RGB")
# w, h = cover.size
# for i in range(2, 6, 1):
#     d = i
#     gan.set_d(d)
#     tmp_secret = redim(secret_img=secret, cover_w=w , cover_h=h, ratio=MODE[d - 1])
#     stego_img, info = gan.hide_adaptive(cover, tmp_secret, h, w, filename=f"oui_{i}.png")
           
#     if stego_img == None:
#         print("refus")
#         continue
# print("chan acc :", gan.measure_channel_acc(cover, h, w))

# gan.trainning(resume = True)
bench(tools, gan, FILE, SECRET_LIST, COVER_LIST, MODE, NB_IMAGE)

