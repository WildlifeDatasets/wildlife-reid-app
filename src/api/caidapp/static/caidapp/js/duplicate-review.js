(() => {
 const note = document.getElementById('retained-note');
 const copies = document.querySelectorAll('.duplicate-copy-note');
 if (note) {
   const original = note.closest('.duplicate-fact').querySelector('.duplicate-original');
   let previous;
   function updateNote(active) {
     original.hidden = note.value === note.defaultValue;
     copies.forEach(button => {
       button.setAttribute('aria-pressed', String(button === active));
       button.textContent = button === active ? 'Undo' : button.dataset.label;
     });
   }
   copies.forEach(button => {
     button.dataset.label = button.textContent;
     button.onclick = () => {
       const undo = button.getAttribute('aria-pressed') === 'true';
       if (![...copies].some(item => item.getAttribute('aria-pressed') === 'true')) previous = note.value;
       note.value = undo ? previous : button.dataset.value;
       updateNote(undo ? null : button);
     };
   });
   note.addEventListener('input', () => updateNote(null));
 }
 document.querySelectorAll('.duplicate-take').forEach(button => button.dataset.label = button.textContent);
 document.querySelectorAll('.duplicate-take').forEach(button=>button.addEventListener('click',()=>{
   const input=document.getElementById(button.dataset.input),enable=input.disabled;
   const fact=button.closest('.duplicate-fact'),value=fact.querySelector('.duplicate-fact-value');
   const original=fact.querySelector('.duplicate-original');
   document.querySelectorAll('.duplicate-take').forEach(other=>{
     const candidate=document.getElementById(other.dataset.input);
     if(candidate.name!==input.name)return;
     candidate.disabled=true;other.setAttribute('aria-pressed','false');
     other.classList.replace('btn-primary','btn-outline-primary');
     other.textContent=other.dataset.label;
   });
   value.textContent=enable?button.dataset.value:original.querySelector('span').textContent;
   original.hidden=!enable;
   if(enable){input.disabled=false;button.setAttribute('aria-pressed','true');
     button.classList.replace('btn-outline-primary','btn-primary');
     button.textContent='Undo';}
 }));
})();

(() => {
    const slider = document.getElementById('duplicate-zoom');
    const layers = [...document.querySelectorAll('.duplicate-zoom-layer')];
    if (!slider || !layers.length) return;
    let x = 0, y = 0;
    function update() {
        const scale = Number(slider.value);
        const limit = (scale - 1) / 2;
        x = Math.max(-limit, Math.min(limit, x));
        y = Math.max(-limit, Math.min(limit, y));
        document.getElementById('duplicate-scale').textContent = scale + '×';
        document.getElementById('duplicate-pan-help').hidden = scale === 1;
        for (const layer of layers) {
            layer.parentElement.classList.toggle('is-zoomed', scale > 1);
            layer.style.transform = 'translate(' + x * 100 + '%, ' + y * 100 + '%) scale(' + scale + ')';
            const image = layer.querySelector('img');
            if (scale > 1 && image.dataset.fullSrc) {
                const preview = image.src;
                image.addEventListener('error', () => { image.src = preview; }, {once: true});
                image.src = image.dataset.fullSrc;
                delete image.dataset.fullSrc;
            }
        }
    }
    slider.oninput = update;
    document.getElementById('duplicate-reset').onclick = () => {
        slider.value = 1;
        update();
    };
    for (const layer of layers) {
        const viewport = layer.parentElement;
        let start;
        viewport.onpointerdown = event => {
            if (slider.valueAsNumber === 1 || !event.isPrimary || event.button !== 0) return;
            viewport.setPointerCapture(event.pointerId);
            start = {x, y, left: event.clientX, top: event.clientY};
        };
        viewport.onpointermove = event => {
            if (!start || !viewport.hasPointerCapture(event.pointerId)) return;
            x = start.x + (event.clientX - start.left) / viewport.clientWidth;
            y = start.y + (event.clientY - start.top) / viewport.clientHeight;
            update();
        };
        viewport.onlostpointercapture = () => { start = null; };
    }
})();
