"""Product photo lookup (INKEEDecoder links) and the name matching used to build it. No network."""

import sys
from pathlib import Path

import pytest

import skiniq.product_images as pi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from fetch_product_images import core, page_image, similarity, slugify  # noqa: E402


@pytest.mark.parametrize("found, wanted", [
    ("COSRX Low pH Good Morning Gel Cleanser", "COSRX Low pH Good Morning Gel Cleanser"),
    ("Hera Sun Mate Airy Sun Milk SPF50+/PA++++", "Hera Sun Mate Airy Sun Milk SPF 50+ / PA++++"),   # rating spelling
    ("innisfree Pore Clearing Facial Foam With Volcanic Clusters",
     "innisfree Volcanic Clusters Pore Clearing Facial Foam"),                                       # word order
    ("Celimax Derma Nature Fresh Blackhead Jojoba Cleansing Oil",
     "Celimax Derma Nature Fresh Blackhead Cleansing Oil"),                                          # one extra word
    ("A'pieu Deep Clean Foam Cleanser", "A'Pieu Deep Clean Foam Cleanser"),
    ("Neogen Black Energy Cream", "Neogen Dermalogy Black Energy Cream"),                    # sub-brand dropped
    ("Round Lab Birch Juice Moisturizing Cleanser", "Round Lab Birch Juice Moisturising Cleanser"),  # spelling
    ("Dr. Jart+ Ceramidin™ Cream", "Dr. Jart+ Ceramidin Cream"),
    ("innisfree Green Tea Balancing Skin Toner Ex", "innisfree Green Tea Balancing Toner"),  # renamed edition
])
def test_same_product_matches(found, wanted):
    assert similarity(found, wanted) >= 0.75


@pytest.mark.parametrize("found, wanted", [
    ("LANEIGE Moisturizing Foam Cleanser", "Laneige Moisturizing Cream Cleanser"),    # different product type
    ("innisfree Volcanic Clusters Pore Clearing Toner 2X", "innisfree Volcanic Clusters Pore Clearing Facial Foam"),
    ("COSRX Advanced Snail 96 Mucin Power Essence", "COSRX Advanced Snail 92 All In One Cream"),
    # one word swapped for another = another product or variant (found in the first full run)
    ("LANEIGE Water Bank Blue Hyaluronic Revitalizing Toner", "Laneige Water Bank Blue Hyaluronic Exfoliating Toner"),
    ("A'pieu My Skin-Fit Sheet Mask (Lime)", "A'Pieu My Skin-Fit Sheet Mask (Olive)"),
    ("Round Lab For Men Birch Juice Moisturizing Toner", "Round Lab For Men Birch Juice Moisturizing Lotion"),
    ("Holika Holika One Solution Super Energy Ampoule (Anti-Wrinkle)",
     "Holika Holika One Solution Super Energy Ampoule (Brightening)"),
    # an extra product-type word is a different product; a dropped variant name is not the variant
    ("innisfree Green Tea Hyaluronic Acid Hydrating Eye Cream", "innisfree Green Tea Hyaluronic Acid Cream"),
    ("innisfree My Real Squeeze Mask", "innisfree My Real Squeeze Mask [Pomegrenate]"),
    ("ROUND LAB Pine Tree Soothing Cica Pad", "Round Lab Pine Tree Soothing Cica Toner"),
])
def test_different_products_do_not_match(found, wanted):
    assert similarity(found, wanted) == 0.0


def test_names_ignore_sun_ratings_and_punctuation():
    assert core("Skinfood Sunflower Airy Sun Stick SPF 50+ PA++++") == "skinfood sunflower airy sun stick"
    assert slugify("A'Pieu Deep Clean Foam Cleanser") == "apieu-deep-clean-foam-cleanser"


def test_page_image_prefers_the_300px_photo():
    base = "https://incidecoder-content.storage.googleapis.com/x/products/p/p_front_photo"
    page = f'<img src="{base}_original.jpeg"> <source srcset="{base}_300x300@2x.jpeg 2x">'
    assert page_image(page) == f"{base}_300x300@2x.jpeg"
    assert page_image(f'<img src="{base}.png">') == f"{base}.png"
    assert page_image("<html>no photo</html>") == ""


def test_page_image_finds_a_photo_kept_under_the_ingredients_folder():
    # some pages show their product photo from another folder, without "front_photo" in its name
    photo = ("https://incidecoder-content.storage.googleapis.com/acc/ingredients/"
             "innisfree-jeju-pomegranate-revitalizing-foam-cleanser/"
             "innisfree-jeju-pomegranate-revitalizing-foam-cleanser_original.jpeg")
    page = ('<img id="logo" src="https://incidecoder-assets.storage.googleapis.com/assets/img/idlogo.png">'
            f'<img src="{photo}" alt="innisfree Jeju Pomegranate Revitalizing Foam Cleanser" >')
    assert page_image(page) == photo


def test_lookup_reads_the_table(tmp_path):
    csv = tmp_path / "images.csv"
    csv.write_text("brand,product,page_url,image_url,match\n"
                   "COSRX,Gel Cleanser,https://inkeedecoder.com/products/a,https://img/a.jpeg,address\n"
                   "COSRX,Missing,,,none\n", encoding="utf-8")
    rows = pi._table(str(csv))  # rows without a photo are left out
    assert rows[("COSRX", "Gel Cleanser")]["image_url"] == "https://img/a.jpeg"
    assert ("COSRX", "Missing") not in rows


def test_unknown_product_has_no_photo():
    assert pi.product_image("No Such Brand", "No Such Product") is None


# ---- tidy_photo: background removal, trim and centring ----------------------------------------

def _png(img) -> bytes:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _tidy(img, **kw):
    import io

    import numpy as np
    from PIL import Image
    out = Image.open(io.BytesIO(pi.tidy_photo(_png(img), **kw)))
    return out, np.asarray(out)


def _bottle(body=(250, 250, 250), size=(200, 400)):
    """White photo with a product drawn in the middle: grey outline, `body` colour inside."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle((60, 80, 140, 360), fill=body, outline=(150, 150, 150), width=3)
    return img


def test_white_background_becomes_transparent_and_product_is_kept():
    out, a = _tidy(_bottle(body=(40, 120, 200)))
    assert out.mode == "RGBA" and out.size == (pi.PHOTO_SIZE, pi.PHOTO_SIZE)
    assert a[0, 0, 3] == 0 and a[-1, -1, 3] == 0          # corners: background removed
    c = pi.PHOTO_SIZE // 2
    assert a[c, c, 3] == 255                               # centre: product


def test_white_product_on_white_background_is_not_erased():
    _, a = _tidy(_bottle(body=(252, 252, 252)))
    c = pi.PHOTO_SIZE // 2
    assert a[c, c, 3] == 255  # the outline stops the background fill


def test_white_bottle_with_a_faint_outline_on_light_grey_is_kept():
    # like COSRX Cica Clear Cleansing Oil: flat light grey background, a white bottle only a little
    # lighter, and no darker outline (every pixel counts as "light background" colour)
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (200, 400), (234, 234, 234))
    d = ImageDraw.Draw(img)
    d.rectangle((60, 80, 140, 360), fill=(242, 242, 242))
    d.rectangle((70, 150, 130, 190), fill=(40, 90, 60))  # dark label text
    _, a = _tidy(img)
    assert a[0, 0, 3] == 0                         # background removed
    ys, xs = (a[..., 3] > 16).nonzero()
    kept = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    assert abs(kept - 81 / 281) < 0.03             # the whole bottle's shape: not only the label, not the photo
    inside = a[ys.min() + 8:ys.max() - 8, xs.min() + 8:xs.max() - 8, 3]  # skip the soft edge
    assert (inside == 255).mean() > 0.99           # no pieces of the bottle erased


def test_product_is_trimmed_and_centred_with_even_margins():
    _, a = _tidy(_bottle(body=(40, 120, 200)))
    import numpy as np
    ys, xs = np.nonzero(a[:, :, 3] > 16)
    height = ys.max() - ys.min() + 1
    assert abs(height - round(pi.PHOTO_FILL * pi.PHOTO_SIZE)) <= 3          # longer side fills 86%
    assert abs(ys.min() - (pi.PHOTO_SIZE - 1 - ys.max())) <= 2               # centred vertically
    assert abs(xs.min() - (pi.PHOTO_SIZE - 1 - xs.max())) <= 2               # centred horizontally


def test_photo_with_a_scene_background_keeps_it():
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(0)
    scene = Image.fromarray(rng.integers(0, 200, (300, 300, 3), dtype=np.uint8))
    _, a = _tidy(scene)
    assert (a[:, :, 3] > 0).sum() > 0.7 * a.shape[0] * a.shape[1]  # nothing cut out


def test_not_an_image_raises():
    with pytest.raises(ValueError):
        pi.tidy_photo(b"<html>not an image</html>")


def test_product_photos_skip_missing_or_non_image_responses(monkeypatch):
    import api.main as api

    class Resp:
        def __init__(self, status, ctype, content):
            self.status_code, self.headers, self.content = status, {"content-type": ctype}, content

    responses = {"https://img/ok.png": Resp(200, "image/png", _png(_bottle(body=(40, 120, 200)))),
                 "https://img/404.png": Resp(404, "text/html", b""),
                 "https://img/html.png": Resp(200, "text/html", b"<html>")}
    monkeypatch.setattr(api.requests, "get", lambda url, timeout: responses[url])
    assert api.product_photo_bytes("https://img/ok.png").startswith(b"\x89PNG")
    assert api.product_photo_bytes("https://img/404.png") is None
    assert api.product_photo_bytes("https://img/html.png") is None


def test_gallery_is_in_sync_with_the_photo_list():
    """docs/gallery is generated from the photo list: rebuild with `python tools/make_gallery.py`."""
    import re

    root = Path(__file__).resolve().parent.parent
    pages = list((root / "docs" / "gallery").glob("*.md"))
    shown = sum(len(re.findall(r"<img ", p.read_text(encoding="utf-8"))) for p in pages)
    with_photo = len(pi._table(str(pi.IMAGES_CSV)))
    assert shown == with_photo, "gallery out of date: run python tools/make_gallery.py"


def test_a_page_without_a_photo_still_gives_its_link(tmp_path):
    csv = tmp_path / "images.csv"
    csv.write_text("brand,product,page_url,image_url,match\n"
                   "Anua,Cleanser,https://inkeedecoder.com/products/b,,address\n"
                   "COSRX,Missing,,,none\n", encoding="utf-8")
    assert pi._pages(str(csv))[("Anua", "Cleanser")] == "https://inkeedecoder.com/products/b"
    assert ("COSRX", "Missing") not in pi._pages(str(csv))


def test_routine_product_without_a_photo_keeps_its_ingredients_link():
    # Anua Heartleaf Gentle Facial Cleanser: INKEEDecoder has its page, but no photo on it
    from skiniq.products import load_products
    p = next(p for p in load_products() if (p.brand, p.name) == ("Anua", "Heartleaf Gentle Facial Cleanser"))
    assert pi.product_image(p.brand, p.name) is None
    assert pi.product_page(p.brand, p.name) == "https://inkeedecoder.com/products/anua-heartleaf-gentle-facial-cleanser"


def test_saved_cutout_shape_replaces_the_automatic_background_removal():
    # a busy background the automatic removal would keep; the saved shape cuts out only the product
    import io

    import numpy as np
    from PIL import Image, ImageDraw
    photo = Image.new("RGB", (200, 400), (120, 160, 90))
    ImageDraw.Draw(photo).rectangle((60, 80, 140, 360), fill=(250, 250, 250))
    shape = Image.new("L", (100, 200), 0)              # saved at another size: resized to the photo
    ImageDraw.Draw(shape).rectangle((30, 40, 70, 180), fill=255)
    buf = io.BytesIO()
    shape.save(buf, format="PNG")
    a = np.asarray(Image.open(io.BytesIO(pi.tidy_photo(_png(photo), mask=buf.getvalue()))))
    c = pi.PHOTO_SIZE // 2
    assert a[0, 0, 3] == 0 and a[c, c, 3] == 255         # background gone, product kept
    assert tuple(a[c, c, :3]) == (250, 250, 250)         # the product's own colours


def test_saved_cutout_can_turn_a_tilted_product_upright():
    # a bottle photographed at a slant: the shape's "rotate" note turns photo and shape together
    import io

    import numpy as np
    from PIL import Image, ImageDraw, PngImagePlugin
    shape = Image.new("L", (400, 400), 0)
    ImageDraw.Draw(shape).rectangle((170, 60, 230, 340), fill=255)   # an upright bottle, 60 x 280...
    shape = shape.rotate(-15)                                        # ...leaning 15 degrees clockwise
    photo = Image.new("RGB", (400, 400), (120, 160, 90))
    photo.paste((250, 250, 250), mask=shape)

    def kept(rotate):
        info = PngImagePlugin.PngInfo()
        if rotate is not None:
            info.add_text("rotate", str(rotate))
        buf = io.BytesIO()
        shape.save(buf, format="PNG", pnginfo=info)
        a = np.asarray(Image.open(io.BytesIO(pi.tidy_photo(_png(photo), mask=buf.getvalue()))))[..., 3]
        ys, xs = np.nonzero(a > 128)
        return (xs.max() - xs.min()) / (ys.max() - ys.min())   # width / height of what is shown

    assert kept(None) > 0.4                   # as photographed: the slant makes it look wide
    assert kept(15) == pytest.approx(60 / 280, abs=0.03)   # turned upright: the bottle's own shape


def test_cutout_lookup_is_tied_to_the_photo_address(tmp_path):
    (tmp_path / pi.cutout_name("https://img/a.jpeg")).write_bytes(b"png")
    assert pi.cutout_mask("https://img/a.jpeg", tmp_path) == b"png"
    assert pi.cutout_mask("https://img/b.jpeg", tmp_path) is None


def test_every_listed_cutout_has_its_saved_shape():
    # tools/make_photo_cutouts.py must be run after editing data/knowledge/photo_cutouts.csv
    import csv
    with pi.CUTOUTS_CSV.open(newline="", encoding="utf-8") as f:
        listed = [(r["brand"], r["product"]) for r in csv.DictReader(f)]
    assert listed
    names = set()
    for brand, name in listed:
        photo = pi.product_image(brand, name)
        assert photo, f"{brand} {name} has no photo"
        assert pi.cutout_mask(photo["image_url"]), f"{brand} {name}: run tools/make_photo_cutouts.py"
        names.add(pi.cutout_name(photo["image_url"]))
    assert {p.name for p in pi.CUTOUTS_DIR.glob("*.png")} == names  # no stale shapes left behind
