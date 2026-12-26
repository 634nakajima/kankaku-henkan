// 保存の名前。アドレスに ?test を付けて開くと、試験用の別の場所を使い、ふだんの作品と設定に触れない
const BOX = /[?&]test\b/.test(location.search) ? 'mogi-microbit-test/' : 'mogi-microbit/';
// CrossCue の小窓の中で開かれたか（模擬Arduino と共通の決まり、版1）。ほかの場所のページが小窓に入れても、単独のページとして動く
const INSIDE = (() => { try { return /[?&]with=crosscue\b/.test(location.search) && parent !== window && parent.location.origin === location.origin; } catch (e) { return false; } })(); if (INSIDE) document.body.classList.add('inside');
