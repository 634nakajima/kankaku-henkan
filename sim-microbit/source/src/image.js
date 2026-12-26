// 保存の名前。アドレスに ?test を付けて開くと、試験用の別の場所を使い、ふだんの作品と設定に触れない
const BOX = /[?&]test\b/.test(location.search) ? 'mogi-microbit-test/' : 'mogi-microbit/';
