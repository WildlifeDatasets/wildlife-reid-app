const gallery = document.querySelector('.gallery');
const slides = Array.from(gallery.querySelectorAll('.slide'));
const controls = gallery.querySelector('.controls');
const [previous, next] = controls.querySelectorAll('button');
let current = 0;

function showPhoto(step) {
    slides[current].hidden = true;
    current = (current + step + slides.length) % slides.length;
    slides[current].hidden = false;
    controls.querySelector('.counter').textContent = String(current + 1).padStart(2, '0');
    controls.style.setProperty('--progress', (current + 1) / slides.length);
}

previous.addEventListener('click', () => showPhoto(-1));
next.addEventListener('click', () => showPhoto(1));
controls.hidden = false;
