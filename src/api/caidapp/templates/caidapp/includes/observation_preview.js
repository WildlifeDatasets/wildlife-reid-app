  function observationBbox(frame) {
    const x = Number.parseFloat(frame.dataset.bboxX);
    const y = Number.parseFloat(frame.dataset.bboxY);
    const width = Number.parseFloat(frame.dataset.bboxWidth);
    const height = Number.parseFloat(frame.dataset.bboxHeight);
    if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return null;
    if (x + width / 2 <= 0 || x - width / 2 >= 1 || y + height / 2 <= 0 || y - height / 2 >= 1) return null;
    return {x: x, y: y, width: width, height: height};
  }
  function syncObservationMediaPreview(frame) {
    const stage = frame.querySelector(".observation-media-stage");
    const image = stage && stage.querySelector("img");
    if (!stage || !image || !image.naturalWidth || !image.naturalHeight) return;
    const frameWidth = frame.clientWidth;
    const frameHeight = frame.clientHeight;
    if (!frameWidth || !frameHeight) return;

    const bbox = observationBbox(frame);
    if (frame.classList.contains("observation-preview-crop") && !bbox) {
      frame.classList.remove("observation-preview-crop");
      const cropBadge = frame.querySelector(".observation-preview-crop-badge");
      if (cropBadge) cropBadge.remove();
      const invalidBboxElement = stage.querySelector(".observation-bbox");
      if (invalidBboxElement) invalidBboxElement.remove();
      if ((frame.getAttribute("title") || "").startsWith("Bounding box zoom:")) frame.removeAttribute("title");
    }
    const useCrop = frame.classList.contains("observation-preview-crop") && bbox;
    let cropLeft = 0;
    let cropTop = 0;
    let cropWidth = 1;
    let cropHeight = 1;
    if (useCrop) {
      // Keep four percentage points of the original media on every available side.
      cropLeft = Math.max(0, bbox.x - bbox.width / 2 - .04);
      cropTop = Math.max(0, bbox.y - bbox.height / 2 - .04);
      const cropRight = Math.min(1, bbox.x + bbox.width / 2 + .04);
      const cropBottom = Math.min(1, bbox.y + bbox.height / 2 + .04);
      cropWidth = cropRight - cropLeft;
      cropHeight = cropBottom - cropTop;
      if (cropWidth <= 0 || cropHeight <= 0) return;
    }

    const cropAspect = (image.naturalWidth * cropWidth) / (image.naturalHeight * cropHeight);
    const frameAspect = frameWidth / frameHeight;
    const stageWidth = frameAspect > cropAspect ? frameHeight * cropAspect : frameWidth;
    const stageHeight = frameAspect > cropAspect ? frameHeight : frameWidth / cropAspect;
    stage.style.left = `${(frameWidth - stageWidth) / 2}px`;
    stage.style.top = `${(frameHeight - stageHeight) / 2}px`;
    stage.style.width = `${stageWidth}px`;
    stage.style.height = `${stageHeight}px`;
    image.style.width = `${stageWidth / cropWidth}px`;
    image.style.height = `${stageHeight / cropHeight}px`;
    image.style.left = `${-cropLeft * stageWidth / cropWidth}px`;
    image.style.top = `${-cropTop * stageHeight / cropHeight}px`;

    const bboxElement = stage.querySelector(".observation-bbox");
    if (bboxElement && bbox) {
      bboxElement.style.left = `${(bbox.x - bbox.width / 2 - cropLeft) / cropWidth * 100}%`;
      bboxElement.style.top = `${(bbox.y - bbox.height / 2 - cropTop) / cropHeight * 100}%`;
      bboxElement.style.width = `${bbox.width / cropWidth * 100}%`;
      bboxElement.style.height = `${bbox.height / cropHeight * 100}%`;
    }
  }
