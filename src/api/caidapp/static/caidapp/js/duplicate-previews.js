(() => {
 const evidence = JSON.parse(document.getElementById('duplicate-evidence')?.textContent || '{}') || {};
 const bboxData = JSON.parse(document.getElementById('duplicate-bboxes')?.textContent || '{}');

 function attach(image) {
   const canvas = image.nextElementSibling;
   if (!canvas?.matches('.duplicate-canvas')) return;
   const boxes = image.dataset.boxes ? JSON.parse(image.dataset.boxes) : bboxData[image.dataset.mediaId] || [];
   function draw(){
     if(!image.naturalWidth||!image.naturalHeight)return;
     const w=image.clientWidth,h=image.clientHeight,dpr=window.devicePixelRatio||1;
     canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
     const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
     const scale=Math.min(w/image.naturalWidth,h/image.naturalHeight),iw=image.naturalWidth*scale,ih=image.naturalHeight*scale;
     const ox=(w-iw)/2,oy=(h-ih)/2;
     ctx.save();ctx.beginPath();ctx.rect(ox,oy,iw,ih);ctx.clip();
     boxes.forEach(([x,y,bw,bh])=>{
       const left=ox+(x-bw/2)*iw,top=oy+(y-bh/2)*ih;
       ctx.strokeStyle='#fff';ctx.lineWidth=4;ctx.strokeRect(left,top,bw*iw,bh*ih);
       ctx.strokeStyle='#dc3545';ctx.lineWidth=2;ctx.strokeRect(left,top,bw*iw,bh*ih);
     });
     if(evidence.polygon&&Number(image.dataset.mediaId)===evidence.source_id){
       ctx.strokeStyle='#ff9900';ctx.lineWidth=3;ctx.beginPath();
       evidence.polygon.forEach(([x,y],i)=>ctx[i?'lineTo':'moveTo'](ox+x*iw,oy+y*ih));ctx.closePath();ctx.stroke();
     }
     ctx.restore();
   }
   image.addEventListener('load', draw);
   if (window.ResizeObserver) new ResizeObserver(draw).observe(image);
   else window.addEventListener('resize', draw);
   if (image.complete) draw();
 }

 function initialize() {
   document.querySelectorAll('.duplicate-image').forEach(attach);
 }
 initialize();
 document.addEventListener('workspace:refreshed', initialize);
})();
