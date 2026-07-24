// Content script — Thống nhất 100% lấy chính xác điểm ảnh của thẻ <img> được click
function getPixelsFromImageElement(imgEl, size = 224) {
  try {
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d", { colorSpace: "srgb" });

    // Vẽ trực tiếp thẻ <img> được click vào canvas 224x224
    ctx.drawImage(imgEl, 0, 0, size, size);
    const imgData = ctx.getImageData(0, 0, size, size, { colorSpace: "srgb" });
    
    return Array.from(imgData.data);
  } catch (e) {
    return null;
  }
}

document.addEventListener("contextmenu", (e) => {
  // Kiểm tra an toàn phiên làm việc Extension
  if (!chrome.runtime || !chrome.runtime.id) return;

  const el = e.target;
  if (!el) return;

  // Tìm thẻ <img> chính xác đang được nhấp vào (dù click ở viền hay trực tiếp)
  let imgEl = null;
  if (el.tagName === "IMG") {
    imgEl = el;
  } else if (el.querySelector && el.querySelector("img")) {
    imgEl = el.querySelector("img");
  } else if (el.parentElement) {
    imgEl = el.parentElement.querySelector("img");
  }

  if (!imgEl) return;

  const foundUrl = imgEl.currentSrc || imgEl.src || imgEl.getAttribute("src");
  const pixels = getPixelsFromImageElement(imgEl, 224);

  if (foundUrl && chrome.runtime && chrome.runtime.id) {
    try {
      chrome.runtime.sendMessage({ 
        action: "setFullImageUrl", 
        url: foundUrl,
        pixels: pixels 
      }, () => {
        if (chrome.runtime.lastError) {
          // Bỏ qua lỗi rác do context bị reload
        }
      });
    } catch (err) {}
  }
}, true);
