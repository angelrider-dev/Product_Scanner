"""
MaalHub Scan – the working system (opens in your browser)
Run:   python app.py      then open  http://127.0.0.1:7860
Prices are read from prices.csv every time (edit it while the app runs).
"""
import os, csv, html, inspect, datetime
import numpy as np, torch, torch.nn as nn, cv2, gradio as gr
from torchvision import models, transforms
from PIL import Image

CONF_THRESHOLD = 0.60
ck = torch.load('model/maalhub_scan.pt', map_location='cpu')
CLASSES, SIZE = ck['classes'], ck['img_size']
ACC = ck.get('test_accuracy', 0)
model = models.mobilenet_v2(weights=None)
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.last_channel, len(CLASSES)))
model.load_state_dict(ck['state_dict']); model.eval()
tf = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize(ck['mean'], ck['std'])])

def pretty(name): return name.replace('_', ' ').title()
def prices():
    try: return {r['product'].strip(): float(r['price_rs']) for r in csv.DictReader(open('prices.csv', encoding='utf-8'))}
    except Exception: return {}
def rs(x): return f"Rs {x:,.0f}"

# ---------------------------------------------------------------- CNN
def gradcam(x, cls):
    feats = {}
    h1 = model.features[-1].register_forward_hook(lambda m, i, o: feats.update(a=o))
    h2 = model.features[-1].register_full_backward_hook(lambda m, gi, go: feats.update(g=go[0]))
    model.zero_grad(); out = model(x); out[0, cls].backward(); h1.remove(); h2.remove()
    w = feats['g'].mean((2, 3), keepdim=True); cam = torch.relu((w*feats['a']).sum(1))[0].detach().numpy()
    return cam/(cam.max() + 1e-8)

# ---------------------------------------------------------------- HTML pieces
def result_html(name=None, conf=0.0, top=None):
    if name is None:
        return ("<div class='mh-result mh-empty'><div class='mh-orb'></div><div class='mh-empty-t'>Upload a product photo</div>"
                "<div class='mh-empty-s'>The CNN will recognise it and show the price here.</div></div>")
    P = prices(); price = P.get(name); sure = conf >= CONF_THRESHOLD
    badge = ("<span class='mh-badge ok'>✔ Recognised</span>" if sure else
             "<span class='mh-badge warn'>⚠ Low confidence – please check before adding</span>")
    bars = "".join(f"<div class='mh-bar-row'><span>{html.escape(pretty(n))}</span><div class='mh-bar'><i style='width:{p*100:.1f}%'></i></div>"
                   f"<b>{p*100:.1f}%</b></div>" for n, p in top)
    price_txt = rs(price) if price is not None else "<span class='mh-missing'>add to prices.csv</span>"
    return (f"<div class='mh-result'>{badge}<div class='mh-name'>{html.escape(pretty(name))}</div>"
            f"<div class='mh-meta'><div><small>Confidence</small><strong>{conf*100:.1f}%</strong></div>"
            f"<div><small>Unit price</small><strong class='coral'>{price_txt}</strong></div></div>"
            f"<div class='mh-top'><small>Top-3 predictions</small>{bars}</div></div>")

def cart_html(cart):
    P = prices()
    if not cart:
        return "<div class='mh-cart-empty'>🛒 Your cart is empty – recognise a product and press <b>Add to cart</b>.</div>", rs(0)
    rows, total = "", 0
    for n, q in cart.items():
        pr = P.get(n, 0); sub = pr*q; total += sub
        rows += f"<tr><td>{html.escape(pretty(n))}</td><td class='c'>{q}</td><td class='r'>{rs(pr)}</td><td class='r'>{rs(sub)}</td></tr>"
    return (f"<table class='mh-table'><thead><tr><th>Product</th><th class='c'>Qty</th><th class='r'>Unit price</th>"
            f"<th class='r'>Subtotal</th></tr></thead><tbody>{rows}</tbody></table>"), rs(total)

def total_html(t): return f"<div class='mh-total'><span>Total</span><strong>{t}</strong></div>"

# ---------------------------------------------------------------- actions
def predict(img):
    if img is None: return result_html(), None, gr.update(), unit_html(None)
    img = img.convert('RGB'); x = tf(img)[None]
    with torch.no_grad(): p = torch.softmax(model(x), 1)[0].numpy()
    k = int(p.argmax()); name = CLASSES[k]
    cam = cv2.resize(gradcam(x, k), img.size)
    heat = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    overlay = Image.fromarray((0.55*np.array(img) + 0.45*heat).astype(np.uint8))
    top = [(CLASSES[i], float(p[i])) for i in np.argsort(-p)[:3]]
    return result_html(name, float(p[k]), top), overlay, gr.update(value=pretty(name)), unit_html(name)

def unit_html(name):
    if not name: return "<div class='mh-unit'>Unit price: –</div>"
    pr = prices().get(name)
    return f"<div class='mh-unit'>Unit price: <b>{rs(pr) if pr is not None else 'not in prices.csv'}</b></div>"

def to_class(label): return next((c for c in CLASSES if pretty(c) == label), None)
def on_choose(label): return unit_html(to_class(label))

def add(cart, label, qty):
    name = to_class(label)
    if not name: t, tot = cart_html(cart); return cart, t, total_html(tot), "<div class='mh-msg warn'>Choose a product first.</div>"
    q = max(1, int(qty or 1)); cart = dict(cart); cart[name] = cart.get(name, 0) + q
    t, tot = cart_html(cart)
    return cart, t, total_html(tot), f"<div class='mh-msg ok'>Added {q} × {html.escape(pretty(name))}</div>"

def remove_last(cart, label):
    name = to_class(label); cart = dict(cart)
    if name in cart:
        cart[name] -= 1
        if cart[name] <= 0: del cart[name]
    t, tot = cart_html(cart); return cart, t, total_html(tot), f"<div class='mh-msg'>Removed one {html.escape(pretty(name or ''))}</div>"

def clear():
    t, tot = cart_html({}); return {}, t, total_html(tot), "<div class='mh-msg'>Cart cleared.</div>", gr.update(value=None, visible=False)

def receipt(cart):
    if not cart: return gr.update(visible=False), "<div class='mh-msg warn'>Cart is empty.</div>"
    os.makedirs('receipts', exist_ok=True); now = datetime.datetime.now(); P = prices()
    path = os.path.join('receipts', f"receipt_{now:%Y%m%d_%H%M%S}.txt"); total = 0
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"MaalHub Scan – Receipt\n{now:%d-%m-%Y %H:%M}\n" + "-"*46 + "\n")
        for n, q in cart.items():
            pr = P.get(n, 0); total += pr*q; f.write(f"{pretty(n)[:22]:22s} {q:3d} x {pr:7,.0f} = Rs {pr*q:9,.0f}\n")
        f.write("-"*46 + f"\nTOTAL{'':28s}Rs {total:9,.0f}\n\nThank you for shopping with MaalHub!\n")
    return gr.update(value=path, visible=True), f"<div class='mh-msg ok'>Receipt saved: {path} – download it below</div>"

# ---------------------------------------------------------------- look & feel
CSS = r"""
:root{--teal:#0f9d8f;--teal-d:#0b7268;--teal-l:#d6f3ef;--coral:#ff6f61;--coral-d:#e8574a;--ink:#16323a;--mute:#5d7479}
body,.gradio-container{background:#f4fbfa !important;color:var(--ink) !important;font-family:'Poppins',system-ui,sans-serif !important}
.gradio-container{max-width:1240px !important;margin:auto !important;position:relative;overflow:hidden}
/* kaleidoscope background: mirrored conic slices that turn very slowly */
.gradio-container::before{content:"";position:fixed;inset:-60vmax;z-index:0;pointer-events:none;
  background:repeating-conic-gradient(from 0deg at 50% 50%,rgba(15,157,143,.10) 0deg 10deg,rgba(255,255,255,0) 10deg 20deg,rgba(255,111,97,.08) 20deg 30deg,rgba(255,255,255,0) 30deg 40deg);
  animation:mh-spin 160s linear infinite}
.gradio-container::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:radial-gradient(circle at 15% 20%,rgba(15,157,143,.22),transparent 40%),radial-gradient(circle at 85% 75%,rgba(255,111,97,.20),transparent 42%),radial-gradient(circle at 50% 50%,rgba(255,255,255,.85),rgba(255,255,255,.55) 60%)}
@keyframes mh-spin{to{transform:rotate(360deg)}}
.gradio-container>*{position:relative;z-index:1}
/* glass cards */
.mh-glass{background:rgba(255,255,255,.62) !important;backdrop-filter:blur(16px) saturate(140%);-webkit-backdrop-filter:blur(16px) saturate(140%);
  border:1px solid rgba(255,255,255,.85) !important;border-radius:22px !important;box-shadow:0 10px 35px rgba(15,80,75,.12),inset 0 1px 0 rgba(255,255,255,.9) !important;padding:18px !important;position:relative;overflow:hidden}
.mh-glass::after{content:"";position:absolute;top:-60%;left:-30%;width:45%;height:220%;transform:rotate(25deg);pointer-events:none;
  background:linear-gradient(90deg,transparent,rgba(255,255,255,.45),transparent);animation:mh-shine 9s ease-in-out infinite}
@keyframes mh-shine{0%,70%{left:-50%}100%{left:130%}}
.mh-glass .block,.mh-glass .form{background:transparent !important;border:none !important;box-shadow:none !important}
/* hero with mirror reflection */
.mh-hero{text-align:center;padding:26px 10px 8px}
.mh-logo{display:inline-flex;align-items:center;gap:10px;font-weight:700;color:var(--teal-d);letter-spacing:.5px;background:rgba(255,255,255,.7);border:1px solid #fff;padding:6px 16px;border-radius:40px;box-shadow:0 4px 14px rgba(15,157,143,.15)}
.mh-title-wrap{position:relative;display:inline-block;margin-top:14px}
.mh-title,.mh-title-reflect{font-size:54px !important;font-weight:800 !important;line-height:1.1 !important;margin:0 !important;display:block;
  background:linear-gradient(100deg,#0b7268,#0f9d8f 40%,#ff6f61 75%,#e8574a);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent !important;color:transparent !important}
.mh-title-reflect{transform:scaleY(-1);opacity:.22;margin-top:-10px !important;height:30px;overflow:hidden;
  -webkit-mask-image:linear-gradient(to top,rgba(0,0,0,.9),transparent 80%);mask-image:linear-gradient(to top,rgba(0,0,0,.9),transparent 80%)}
.mh-sub{color:var(--mute);font-size:16px;margin-top:2px}
.mh-chips{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:14px}
.mh-chip{background:rgba(255,255,255,.75);border:1px solid #fff;border-radius:14px;padding:8px 16px;box-shadow:0 4px 14px rgba(15,80,75,.08);font-size:13px;color:var(--mute)}
.mh-chip b{display:block;font-size:18px;color:var(--ink)} .mh-chip.coral b{color:var(--coral-d)} .mh-chip.teal b{color:var(--teal-d)}
.mh-h{font-weight:700;font-size:17px;color:var(--ink);margin:0 0 8px;display:flex;align-items:center;gap:8px}
.mh-h i{width:9px;height:9px;border-radius:50%;background:linear-gradient(135deg,var(--teal),var(--coral));display:inline-block}
/* result card */
.mh-result{border-radius:18px;padding:18px;background:linear-gradient(135deg,rgba(214,243,239,.9),rgba(255,255,255,.9) 55%,rgba(255,226,222,.85));border:1px solid #fff;min-height:250px}
.mh-empty{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center}
.mh-orb{width:70px;height:70px;border-radius:50%;background:conic-gradient(var(--teal),var(--coral),var(--teal));animation:mh-spin 6s linear infinite;box-shadow:0 0 30px rgba(15,157,143,.35);margin-bottom:12px}
.mh-empty-t{font-weight:700;font-size:20px} .mh-empty-s{color:var(--mute)}
.mh-badge{display:inline-block;font-size:12px;font-weight:600;padding:5px 12px;border-radius:30px}
.mh-badge.ok{background:var(--teal-l);color:var(--teal-d)} .mh-badge.warn{background:#ffe3df;color:var(--coral-d)}
.mh-name{font-size:34px;font-weight:800;margin:10px 0 6px;color:var(--ink)}
.mh-meta{display:flex;gap:14px;margin-bottom:14px}
.mh-meta div{flex:1;background:rgba(255,255,255,.8);border-radius:14px;padding:10px 14px;border:1px solid #fff}
.mh-meta small,.mh-top small{display:block;color:var(--mute);font-size:12px;text-transform:uppercase;letter-spacing:.6px}
.mh-meta strong{font-size:24px;color:var(--teal-d)} .mh-meta strong.coral{color:var(--coral-d)}
.mh-missing{font-size:14px;color:var(--coral-d)}
.mh-bar-row{display:grid;grid-template-columns:150px 1fr 58px;gap:10px;align-items:center;margin-top:8px;font-size:14px}
.mh-bar{height:10px;border-radius:10px;background:rgba(15,157,143,.12);overflow:hidden}
.mh-bar i{display:block;height:100%;border-radius:10px;background:linear-gradient(90deg,var(--teal),var(--coral))}
.mh-bar-row b{text-align:right;color:var(--ink)}
/* billing */
.mh-unit{background:rgba(255,255,255,.8);border:1px solid #fff;border-radius:12px;padding:12px 14px;color:var(--mute);margin-top:22px}
.mh-unit b{color:var(--coral-d);font-size:18px}
.mh-table{width:100%;border-collapse:separate;border-spacing:0;border-radius:14px;overflow:hidden;background:rgba(255,255,255,.85)}
.mh-table thead tr{background:linear-gradient(90deg,var(--teal-d),var(--teal))}
.mh-table th{background:transparent !important;color:#fff !important;font-weight:600;padding:11px 14px;text-align:left}
.mh-table,.mh-table th,.mh-table td{border:none !important}
.mh-table td{padding:10px 14px;border-bottom:1px solid #e3f1ef !important;color:var(--ink)} .mh-table tr:nth-child(even) td{background:rgba(214,243,239,.35)}
.mh-table .c{text-align:center} .mh-table .r{text-align:right}
.mh-cart-empty{padding:22px;text-align:center;color:var(--mute);background:rgba(255,255,255,.7);border-radius:14px;border:1px dashed #b9ded9}
.mh-total{display:flex;justify-content:space-between;align-items:center;margin-top:12px;padding:16px 20px;border-radius:16px;color:#fff;
  background:linear-gradient(110deg,var(--coral-d),var(--coral) 55%,#ff9a8f);box-shadow:0 10px 25px rgba(255,111,97,.35)}
.mh-total span{font-size:15px;letter-spacing:1px;text-transform:uppercase;color:#fff !important} .mh-total strong{font-size:30px;color:#fff !important}
.mh-msg{margin-top:6px;padding:8px 12px;border-radius:10px;background:rgba(255,255,255,.7);color:var(--mute);font-size:14px}
.mh-msg.ok{background:var(--teal-l);color:var(--teal-d)} .mh-msg.warn{background:#ffe3df;color:var(--coral-d)}
/* buttons and inputs */
button.mh-primary{background:linear-gradient(110deg,var(--teal-d),var(--teal)) !important;color:#fff !important;border:none !important;border-radius:14px !important;font-weight:600 !important;box-shadow:0 8px 20px rgba(15,157,143,.35) !important}
button.mh-coral{background:linear-gradient(110deg,var(--coral-d),var(--coral)) !important;color:#fff !important;border:none !important;border-radius:14px !important;font-weight:600 !important;box-shadow:0 8px 20px rgba(255,111,97,.35) !important}
button.mh-ghost{background:rgba(255,255,255,.85) !important;color:var(--teal-d) !important;border:1px solid #bfe6e0 !important;border-radius:14px !important;font-weight:600 !important}
button.mh-primary:hover,button.mh-coral:hover,button.mh-ghost:hover{transform:translateY(-1px);filter:brightness(1.05)}
.mh-glass input,.mh-glass textarea,.mh-glass select{background:rgba(255,255,255,.9) !important;color:var(--ink) !important;border-radius:12px !important}
.mh-glass label span,.mh-glass .label-wrap span{color:var(--mute) !important}
.mh-img,.mh-img *{border-radius:16px !important}
.mh-foot{text-align:center;color:var(--mute);font-size:13px;padding:16px}
.tab-nav button,.tabs button{font-weight:600 !important}
.tab-nav button.selected,.tabs button.selected{color:var(--teal-d) !important;border-color:var(--teal) !important}
footer{display:none !important}
"""
JS = """() => { const u = new URL(window.location); if (u.searchParams.get('__theme') !== 'light') {
  u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"""
HEAD = "<link href='https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap' rel='stylesheet'>"
THEME = gr.themes.Soft(primary_hue='teal', secondary_hue='orange', neutral_hue='slate')

# ---------------------------------------------------------------- layout
_style = dict(theme=THEME, css=CSS, js=JS, head=HEAD)
_blocks_kw = {k: v for k, v in _style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}   # Gradio 4/5
_launch_kw = {k: v for k, v in _style.items() if k not in _blocks_kw and k in inspect.signature(gr.Blocks.launch).parameters}  # Gradio 6

with gr.Blocks(title="MaalHub Scan", **_blocks_kw) as demo:
    cart = gr.State({})
    gr.HTML(f"""<div class='mh-hero'><div><span class='mh-logo'>🛒 MaalHub</span></div>
      <div class='mh-title-wrap'><div class='mh-title'>MaalHub Scan</div><div class='mh-title-reflect' aria-hidden='true'>MaalHub Scan</div></div>
      <div class='mh-sub'>AI grocery product recognition &amp; smart billing – powered by a Convolutional Neural Network</div>
      <div class='mh-chips'><div class='mh-chip teal'><b>{len(CLASSES)}</b>products</div>
      <div class='mh-chip coral'><b>{ACC*100:.1f}%</b>test accuracy</div><div class='mh-chip'><b>MobileNetV2</b>CNN model</div>
      <div class='mh-chip'><b>Grad-CAM</b>explainable AI</div></div></div>""")
    with gr.Tab("Scan & Bill"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes='mh-glass'):
                gr.HTML("<div class='mh-h'><i></i>1 · Product photo</div>")
                img = gr.Image(type='pil', sources=['upload', 'clipboard'], show_label=False, height=330, elem_classes='mh-img')
                btn = gr.Button("🔍  Recognise product", elem_classes='mh-primary', size='lg')
                demo_files = sorted(os.path.join('demo_images', f) for f in os.listdir('demo_images')) if os.path.isdir('demo_images') else []
                if demo_files:
                    gr.Examples(demo_files, inputs=img, label="Test images (not used in training) – click one", examples_per_page=12)
            with gr.Column(scale=6, elem_classes='mh-glass'):
                gr.HTML("<div class='mh-h'><i></i>2 · CNN result</div>")
                result = gr.HTML(result_html())
                cam = gr.Image(label="Where the CNN looked (Grad-CAM)", height=230, interactive=False, elem_classes='mh-img')
        with gr.Column(elem_classes='mh-glass'):
            gr.HTML("<div class='mh-h'><i></i>3 · Smart billing</div>")
            with gr.Row():
                choose = gr.Dropdown([pretty(c) for c in CLASSES], label="Product (auto-filled by the CNN – change it if wrong)", scale=3)
                qty = gr.Number(value=1, precision=0, minimum=1, label="Quantity", scale=1)
                unit = gr.HTML(unit_html(None))
            with gr.Row():
                add_b = gr.Button("➕  Add to cart", elem_classes='mh-coral')
                rem_b = gr.Button("➖  Remove one", elem_classes='mh-ghost')
                clr_b = gr.Button("🗑  Clear cart", elem_classes='mh-ghost')
                rec_b = gr.Button("🧾  Save receipt", elem_classes='mh-primary')
            status = gr.HTML()
            first_t, first_tot = cart_html({})
            table = gr.HTML(first_t); total = gr.HTML(total_html(first_tot))
            rfile = gr.File(label="Receipt file", visible=False)
    with gr.Tab("Model report"):
        with gr.Column(elem_classes='mh-glass'):
            txt = open('reports/metrics.txt', encoding='utf-8').read() if os.path.exists('reports/metrics.txt') else "Run train_model.py first."
            gr.HTML("<div class='mh-h'><i></i>Test results</div>")
            gr.Code(txt, language=None, label="metrics.txt", interactive=False)
            with gr.Row():
                for f in ['reports/training_curves.png', 'reports/confusion_matrix.png']:
                    if os.path.exists(f): gr.Image(f, label=os.path.basename(f), interactive=False, elem_classes='mh-img')
    gr.HTML("<div class='mh-foot'>MaalHub Scan · Zohaib Safdar (23021519-062) · Introduction to Deep Learning project</div>")

    btn.click(predict, img, [result, cam, choose, unit])
    img.change(predict, img, [result, cam, choose, unit])
    choose.change(on_choose, choose, unit)
    add_b.click(add, [cart, choose, qty], [cart, table, total, status])
    rem_b.click(remove_last, [cart, choose], [cart, table, total, status])
    clr_b.click(clear, None, [cart, table, total, status, rfile])
    rec_b.click(receipt, cart, [rfile, status])

if __name__ == '__main__':
    demo.launch(inbrowser=True, **_launch_kw)