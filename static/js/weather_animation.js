// weatherAnimations.js

export function createRainDrops(numDrops = 50) {
  const overlay = document.querySelector('.weather-overlay');
  overlay.innerHTML = '';

  for (let i = 0; i < numDrops; i++) {
    const drop = document.createElement('div');
    drop.classList.add('raindrop');
    drop.style.left = `${Math.random() * 100}vw`;
    drop.style.animationDelay = `${Math.random() * 2}s`;
    drop.style.animationDuration = `${0.5 + Math.random() * 0.5}s`;
    overlay.appendChild(drop);
  }
}

export function createSnowflakes(numFlakes = 50) {
  const overlay = document.querySelector('.weather-overlay');
  overlay.innerHTML = '';

  for (let i = 0; i < numFlakes; i++) {
    const flake = document.createElement('div');
    flake.classList.add('snowflake');
    flake.style.left = `${Math.random() * 100}vw`;
    flake.style.animationDelay = `${Math.random() * 5}s`;
    flake.style.animationDuration = `${5 + Math.random() * 5}s`;
    flake.style.opacity = Math.random();
    flake.style.fontSize = `${10 + Math.random() * 20}px`;
    flake.textContent = '❄';
    overlay.appendChild(flake);
  }
}

export function createLightningEffect() {
  const overlay = document.querySelector('.weather-overlay');
  overlay.innerHTML = '';

  const flash = document.createElement('div');
  flash.classList.add('lightning-flash');
  overlay.appendChild(flash);

  function flashLightning() {
    flash.style.opacity = '0.8';
    setTimeout(() => {
      flash.style.opacity = '0';
    }, 100);

    const next = 2000 + Math.random() * 3000;
    setTimeout(flashLightning, next);
  }
  flashLightning();
}

export function createSunAnimation() {
  const overlay = document.querySelector('.weather-overlay');
  overlay.innerHTML = '';

  const sun = document.createElement('div');
  sun.classList.add('sun');
  overlay.appendChild(sun);
}

export function removeAllEffects() {
  const overlay = document.querySelector('.weather-overlay');
  overlay.innerHTML = '';
}

