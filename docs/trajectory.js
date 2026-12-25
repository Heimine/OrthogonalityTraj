(() => {
  const get = id => document.getElementById(id);
  const slider = get('progress'), play = get('play'), graph = get('trace');
  let rows, best, times, unit, frame;
  const ctx = graph.getContext('2d');
  let axes, split;
  function dot(x,y,color,radius,outline) {
    ctx.beginPath();
    ctx.arc(x,y,radius,0,2*Math.PI);
    ctx.fillStyle=color;
    ctx.fill();
    if(outline) {
      ctx.strokeStyle=outline;
      ctx.lineWidth=2;
      ctx.stroke();
    }
  }
  function star(x,y,r) {
    ctx.beginPath();
    for(let j=0;j<10;j++) {
      const angle=j*Math.PI/5-Math.PI/2, size=j%2?r*.38:r;
      ctx.lineTo(x+size*Math.cos(angle),y+size*Math.sin(angle));
    }
    ctx.closePath();
    ctx.fillStyle='gold';
    ctx.fill();
    ctx.lineWidth=2;
    ctx.strokeStyle='black';
    ctx.stroke();
  }
  function draw(i) {
    slider.value = i;
    const [t,a,b,q] = rows[i];
    get('stamp').textContent = unit + ' ' + t.toLocaleString('en-US');
    slider.setAttribute('aria-valuetext', get('stamp').textContent);
    get('values').textContent = `a = ${a.toFixed(3)} · b = ${b.toFixed(3)} · Residual ${i ? (100*q).toFixed(1)+'%' : '—'}`;
    if(!axes.complete || !axes.naturalWidth) return;
    ctx.drawImage(axes,0,0);
    // Rows contain time, a, b, residual, then Matplotlib coordinates and colors.
    ctx.beginPath();
    for(let j=0;j<=i;j++) ctx.lineTo(rows[j][4],rows[j][5]);
    ctx.lineWidth=5.5;
    ctx.strokeStyle='rgba(153,153,153,.5)';
    ctx.stroke();
    for(let j=0;j<=i;j++) {
      const [,,,,x,y,color,u,v,lineColor,mark]=rows[j];
      dot(x,y,color,8.2);
      if(!j) continue;
      const prev=rows[j-1];
      if(j>1 && (rows[j][0]<=split || prev[0]>split)) {
        ctx.beginPath();
        ctx.moveTo(prev[7],prev[8]);
        ctx.lineTo(u,v);
        ctx.lineWidth=7.2;
        ctx.strokeStyle=lineColor;
        ctx.stroke();
      }
      if(mark || j===i) dot(u,v,color,8,'white');
    }
    dot(rows[i][4],rows[i][5],rows[i][6],11,'#202b40');
    if(i>=best) {
      star(rows[best][4],rows[best][5],27);
      star(rows[best][7],rows[best][8],21);
    }
  }
  function stop() {
    cancelAnimationFrame(frame);
    frame=null;
    play.textContent=slider.value===slider.max?'Replay':'Play';
  }
  function reset() {
    ({rows,best}=checkpoints[dataset.value]);
    unit=dataset.value==='MOG'?'Step':dataset.value.startsWith('ImageNet') || dataset.value.startsWith('CELEBA')?'Epoch':'kimg';
    const log=t=>Math.log(t/rows[1][0]);
    times=rows.map(([t])=>t ? .04+.96*log(t)/log(rows.at(-1)[0]) : 0);
    [graph.width,graph.height]=checkpoints[dataset.value].size;
    split=({MOG:1200, CELEBA4096:400, AFHQ2048:8000})[dataset.value] || 4000;
    axes=new Image();
    axes.onload=()=>draw(+slider.value);
    axes.src=dataset.value+'-axes.png';
    slider.max=rows.length-1;
    draw(rows.length-1);
    stop();
    get('controls').hidden=false;
    plot.hidden=true;
  }
  slider.oninput=()=>{draw(+slider.value);stop()};
  get('best').onclick=()=>{draw(best);stop()};
  play.onclick=()=>{
    if(frame) return stop();
    if(slider.value===slider.max) draw(0);
    const start=performance.now()-times[+slider.value]*12000;
    play.textContent='Pause';
    function tick(now) {
      let i=+slider.value;
      while(times[i+1]<=(now-start)/12000) i++;
      if(i!==+slider.value) draw(i);
      if(i===rows.length-1) return stop();
      frame=requestAnimationFrame(tick);
    }
    frame=requestAnimationFrame(tick);
  };
  dataset.addEventListener('change',reset);
  reset();
})();
