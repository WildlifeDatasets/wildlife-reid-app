(() => {
 document.querySelectorAll('.duplicate-copy-note').forEach(button=>button.addEventListener('click',()=>{
   const note=document.getElementById('retained-note'),fact=button.closest('.duplicate-fact');
   const active=button.getAttribute('aria-pressed')==='true';
   if(!active)button.dataset.previous=note.value;
   note.value=active?button.dataset.previous:button.dataset.value;
   button.setAttribute('aria-pressed',String(!active));button.textContent=active?'Use other note':'Undo';
   fact.querySelector('.duplicate-original').hidden=active;
   note.dispatchEvent(new Event('input'));
 }));
 const note=document.getElementById('retained-note');
 if(note)note.addEventListener('input',()=>{
   const original=note.closest('.duplicate-fact').querySelector('.duplicate-original');
   original.hidden=note.value===note.defaultValue;
 });
 document.querySelectorAll('.duplicate-take').forEach(button=>button.addEventListener('click',()=>{
   const input=document.getElementById(button.dataset.input),enable=input.disabled;
   const fact=button.closest('.duplicate-fact'),value=fact.querySelector('.duplicate-fact-value');
   const original=fact.querySelector('.duplicate-original');
   document.querySelectorAll('.duplicate-take').forEach(other=>{
     const candidate=document.getElementById(other.dataset.input);
     if(candidate.name!==input.name)return;
     candidate.disabled=true;other.setAttribute('aria-pressed','false');
     other.classList.replace('btn-primary','btn-outline-primary');
     other.textContent='Use other value';
   });
   value.textContent=enable?button.dataset.value:original.querySelector('span').textContent;
   original.hidden=!enable;
   if(enable){input.disabled=false;button.setAttribute('aria-pressed','true');
     button.classList.replace('btn-outline-primary','btn-primary');
     button.textContent='Undo';}
 }));
 const evidence=JSON.parse(document.getElementById('duplicate-evidence').textContent);
 const bboxData=JSON.parse(document.getElementById('duplicate-bboxes').textContent);
 document.querySelectorAll('.duplicate-image').forEach(image=>{
   const canvas=[...document.querySelectorAll('.duplicate-canvas')].find(c=>c.dataset.mediaId===image.dataset.mediaId);
   function draw(){
     if(!image.naturalWidth||!image.naturalHeight)return;
     const w=image.clientWidth,h=image.clientHeight,dpr=window.devicePixelRatio||1;
     canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
     const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);
     const scale=Math.min(w/image.naturalWidth,h/image.naturalHeight),iw=image.naturalWidth*scale,ih=image.naturalHeight*scale;
     const ox=(w-iw)/2,oy=(h-ih)/2;
     ctx.save();ctx.beginPath();ctx.rect(ox,oy,iw,ih);ctx.clip();
     (bboxData[image.dataset.mediaId]||[]).forEach(([x,y,bw,bh])=>{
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
   image.addEventListener('load',draw);
   if (window.ResizeObserver) new ResizeObserver(draw).observe(image);
   else window.addEventListener('resize',draw);
   if (image.complete) draw();
 });
})();
