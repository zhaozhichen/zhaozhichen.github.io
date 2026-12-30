/**
 * ScaleFlow Ultra-Low-Latency Chinese / Pinyin / English Fuzzy Matcher
 *
 * Converts arbitrary CJK text to toneless Mandarin Pinyin using the browser/Node
 * built-in Intl.Collator('zh-Hans-CN-u-co-pinyin') — zero external dictionaries,
 * works for both the 80 built-in items and any user-uploaded custom packs.
 */

// Standard Mandarin syllable boundary anchors (first character of each syllable in
// ICU zh-Hans-CN-u-co-pinyin order). Sorted & validated against the collator at load.
const RAW_ANCHORS = [
  ['a', '阿'], ['ai', '哀'], ['an', '安'], ['ang', '肮'], ['ao', '凹'],
  ['ba', '八'], ['bai', '白'], ['ban', '班'], ['bang', '邦'], ['bao', '包'],
  ['bei', '卑'], ['ben', '奔'], ['beng', '崩'], ['bi', '逼'], ['bian', '边'],
  ['biao', '标'], ['bie', '憋'], ['bin', '宾'], ['bing', '冰'], ['bo', '拨'], ['bu', '不'],
  ['ca', '擦'], ['cai', '猜'], ['can', '餐'], ['cang', '仓'], ['cao', '操'],
  ['ce', '册'], ['cen', '参'], ['ceng', '曾'], ['cha', '插'], ['chai', '拆'],
  ['chan', '搀'], ['chang', '昌'], ['chao', '超'], ['che', '车'], ['chen', '尘'],
  ['cheng', '撑'], ['chi', '吃'], ['chong', '充'], ['chou', '抽'], ['chu', '出'],
  ['chuai', '揣'], ['chuan', '川'], ['chuang', '窗'], ['chui', '吹'], ['chun', '春'],
  ['chuo', '戳'], ['ci', '疵'], ['cong', '匆'], ['cou', '凑'], ['cu', '粗'],
  ['cuan', '蹿'], ['cui', '催'], ['cun', '村'], ['cuo', '搓'],
  ['da', '搭'], ['dai', '呆'], ['dan', '丹'], ['dang', '当'], ['dao', '刀'],
  ['de', '得'], ['dei', '得'], ['deng', '登'], ['di', '低'], ['dian', '颠'],
  ['diao', '雕'], ['die', '爹'], ['ding', '丁'], ['diu', '丢'], ['dong', '东'],
  ['dou', '兜'], ['du', '都'], ['duan', '端'], ['dui', '堆'], ['dun', '敦'], ['duo', '多'],
  ['e', '鹅'], ['ei', '诶'], ['en', '恩'], ['er', '儿'],
  ['fa', '发'], ['fan', '帆'], ['fang', '方'], ['fei', '飞'], ['fen', '分'],
  ['feng', '风'], ['fo', '佛'], ['fou', '否'], ['fu', '夫'],
  ['ga', '嘎'], ['gai', '该'], ['gan', '干'], ['gang', '刚'], ['gao', '高'],
  ['ge', '哥'], ['gei', '给'], ['gen', '根'], ['geng', '耕'], ['gong', '工'],
  ['gou', '勾'], ['gu', '姑'], ['gua', '瓜'], ['guai', '乖'], ['guan', '关'],
  ['guang', '光'], ['gui', '归'], ['gun', '滚'], ['guo', '锅'],
  ['ha', '哈'], ['hai', '孩'], ['han', '酣'], ['hang', '夯'], ['hao', '蒿'],
  ['he', '喝'], ['hei', '黑'], ['hen', '痕'], ['heng', '亨'], ['hong', '轰'],
  ['hou', '侯'], ['hu', '呼'], ['hua', '花'], ['huai', '怀'], ['huan', '欢'],
  ['huang', '荒'], ['hui', '灰'], ['hun', '昏'], ['huo', '豁'],
  ['ji', '击'], ['jia', '加'], ['jian', '尖'], ['jiang', '江'], ['jiao', '交'],
  ['jie', '阶'], ['jin', '斤'], ['jing', '京'], ['jiong', '窘'], ['jiu', '纠'],
  ['ju', '居'], ['juan', '捐'], ['jue', '撅'], ['jun', '军'],
  ['ka', '咖'], ['kai', '开'], ['kan', '刊'], ['kang', '康'], ['kao', '尻'],
  ['ke', '科'], ['ken', '肯'], ['keng', '坑'], ['kong', '空'], ['kou', '抠'],
  ['ku', '枯'], ['kua', '夸'], ['kuai', '块'], ['kuan', '宽'], ['kuang', '筐'],
  ['kui', '亏'], ['kun', '昆'], ['kuo', '阔'],
  ['la', '拉'], ['lai', '来'], ['lan', '兰'], ['lang', '郎'], ['lao', '捞'],
  ['le', '乐'], ['lei', '勒'], ['leng', '棱'], ['li', '哩'], ['lia', '俩'],
  ['lian', '连'], ['liang', '良'], ['liao', '撩'], ['lie', '列'], ['lin', '林'],
  ['ling', '拎'], ['liu', '溜'], ['long', '龙'], ['lou', '搂'], ['lu', '撸'],
  ['lv', '驴'], ['luan', '峦'], ['lue', '略'], ['lun', '伦'], ['luo', '罗'],
  ['ma', '妈'], ['mai', '埋'], ['man', '蛮'], ['mang', '芒'], ['mao', '猫'],
  ['me', '么'], ['mei', '没'], ['men', '闷'], ['meng', '蒙'], ['mi', '咪'],
  ['mian', '棉'], ['miao', '苗'], ['mie', '咩'], ['min', '民'], ['ming', '名'],
  ['miu', '谬'], ['mo', '摸'], ['mou', '谋'], ['mu', '模'],
  ['na', '拿'], ['nai', '乃'], ['nan', '男'], ['nang', '囊'], ['nao', '挠'],
  ['ne', '呢'], ['nei', '内'], ['nen', '嫩'], ['neng', '能'], ['ni', '妮'],
  ['nian', '拈'], ['niang', '娘'], ['niao', '鸟'], ['nie', '捏'], ['nin', '您'],
  ['ning', '宁'], ['niu', '牛'], ['nong', '农'], ['nu', '奴'], ['nv', '女'],
  ['nuan', '暖'], ['nue', '虐'], ['nuo', '挪'],
  ['o', '哦'], ['ou', '欧'],
  ['pa', '啪'], ['pai', '拍'], ['pan', '攀'], ['pang', '旁'], ['pao', '抛'],
  ['pei', '胚'], ['pen', '喷'], ['peng', '烹'], ['pi', '批'], ['pian', '偏'],
  ['piao', '飘'], ['pie', '撇'], ['pin', '拼'], ['ping', '乒'], ['po', '坡'],
  ['pou', '剖'], ['pu', '扑'],
  ['qi', '七'], ['qia', '掐'], ['qian', '千'], ['qiang', '枪'], ['qiao', '敲'],
  ['qie', '切'], ['qin', '亲'], ['qing', '青'], ['qiong', '穷'], ['qiu', '丘'],
  ['qu', '区'], ['quan', '圈'], ['que', '缺'], ['qun', '群'],
  ['ran', '然'], ['rang', '嚷'], ['rao', '饶'], ['re', '惹'], ['ren', '人'],
  ['reng', '扔'], ['ri', '日'], ['rong', '容'], ['rou', '柔'], ['ru', '如'],
  ['ruan', '软'], ['rui', '蕊'], ['run', '闰'], ['ruo', '若'],
  ['sa', '撒'], ['sai', '塞'], ['san', '三'], ['sang', '桑'], ['sao', '骚'],
  ['se', '色'], ['sen', '森'], ['seng', '僧'], ['sha', '杀'], ['shai', '筛'],
  ['shan', '山'], ['shang', '商'], ['shao', '烧'], ['she', '奢'], ['shen', '申'],
  ['sheng', '升'], ['shi', '尸'], ['shou', '收'], ['shu', '书'], ['shua', '刷'],
  ['shuai', '摔'], ['shuan', '栓'], ['shuang', '双'], ['shui', '谁'], ['shun', '吮'],
  ['shuo', '说'], ['si', '丝'], ['song', '松'], ['sou', '搜'], ['su', '苏'],
  ['suan', '酸'], ['sui', '虽'], ['sun', '孙'], ['suo', '唆'],
  ['ta', '他'], ['tai', '胎'], ['tan', '坍'], ['tang', '汤'], ['tao', '涛'],
  ['te', '特'], ['teng', '疼'], ['ti', '梯'], ['tian', '天'], ['tiao', '挑'],
  ['tie', '贴'], ['ting', '厅'], ['tong', '通'], ['tou', '偷'], ['tu', '突'],
  ['tuan', '湍'], ['tui', '推'], ['tun', '吞'], ['tuo', '托'],
  ['wa', '挖'], ['wai', '歪'], ['wan', '弯'], ['wang', '汪'], ['wei', '威'],
  ['wen', '温'], ['weng', '翁'], ['wo', '窝'], ['wu', '乌'],
  ['xi', '夕'], ['xia', '瞎'], ['xian', '先'], ['xiang', '乡'], ['xiao', '消'],
  ['xie', '些'], ['xin', '心'], ['xing', '星'], ['xiong', '兄'], ['xiu', '休'],
  ['xu', '虚'], ['xuan', '宣'], ['xue', '靴'], ['xun', '勋'],
  ['ya', '压'], ['yan', '烟'], ['yang', '央'], ['yao', '妖'], ['ye', '耶'],
  ['yi', '一'], ['yin', '因'], ['ying', '应'], ['yo', '哟'], ['yong', '拥'],
  ['you', '优'], ['yu', '迂'], ['yuan', '冤'], ['yue', '约'], ['yun', '晕'],
  ['za', '匝'], ['zai', '栽'], ['zan', '簪'], ['zang', '脏'], ['zao', '遭'],
  ['ze', '则'], ['zei', '贼'], ['zen', '怎'], ['zeng', '增'], ['zha', '渣'],
  ['zhai', '摘'], ['zhan', '沾'], ['zhang', '张'], ['zhao', '招'], ['zhe', '遮'],
  ['zhen', '珍'], ['zheng', '争'], ['zhi', '之'], ['zhong', '中'], ['zhou', '州'],
  ['zhu', '朱'], ['zhua', '抓'], ['zhuai', '拽'], ['zhuan', '专'], ['zhuang', '庄'],
  ['zhui', '追'], ['zhun', '屯'], ['zhuo', '捉'], ['zi', '资'], ['zong', '宗'],
  ['zou', '邹'], ['zu', '租'], ['zuan', '钻'], ['zui', '嘴'], ['zun', '尊'], ['zuo', '作'],
];

// Explicit overrides for common polyphones / names in artworks, animals, cities, movies
const POLYPHONE_OVERRIDES = {
  '长': 'chang', '重': 'chong', '乐': 'le', '行': 'xing', '阿': 'a',
  '娜': 'na', '呐': 'na', '纳': 'na', '莎': 'sha', '沙': 'sha',
  '蒙': 'meng', '梦': 'meng', '孟': 'meng', '猛': 'meng',
  '神': 'shen', '深': 'shen', '奈': 'nai', '耐': 'nai', '川': 'chuan',
  '冲': 'chong', '充': 'chong', '浪': 'lang', '朗': 'lang', '里': 'li', '丽': 'li', '莉': 'li', '李': 'li', '梨': 'li', '黎': 'li',
  '梵': 'fan', '凡': 'fan', '范': 'fan', '蒂': 'di', '第': 'di', '帝': 'di',
  '芙': 'fu', '弗': 'fu', '佛': 'fo', '斯': 'si', '丝': 'si', '私': 'si',
  '维': 'wei', '威': 'wei', '伟': 'wei', '韦': 'wei',
  '埃': 'ai', '艾': 'ai', '爱': 'ai', '菲': 'fei', '飞': 'fei', '非': 'fei',
  '尼': 'ni', '妮': 'ni', '泥': 'ni', '悉': 'xi', '西': 'xi', '希': 'xi', '雪': 'xue',
  '卡': 'ka', '咖': 'ka', '萨': 'sa', '撒': 'sa', '布': 'bu', '兰': 'lan', '蓝': 'lan', '篮': 'lan',
  '绿': 'lv', '旅': 'lv', '驴': 'lv', '女': 'nv',
  '曲': 'qu', '趣': 'qu', '去': 'qu', '都': 'du', '会': 'hui',
  '弹': 'dan', '藏': 'zang', '朝': 'chao', '调': 'diao', '露': 'lu',
  '冠': 'guan', '干': 'gan', '地': 'di', '得': 'de', '着': 'zhe', '了': 'le',
  '为': 'wei', '发': 'fa', '还': 'hai', '间': 'jian', '数': 'shu', '传': 'chuan',
  '降': 'jiang', '觉': 'jue', '角': 'jiao', '劲': 'jin', '禁': 'jin', '空': 'kong',
  '落': 'luo', '模': 'mo', '难': 'nan', '宁': 'ning', '奇': 'qi', '齐': 'qi',
  '强': 'qiang', '切': 'qie', '亲': 'qin', '塞': 'sai', '散': 'san', '少': 'shao',
  '舍': 'she', '盛': 'sheng', '省': 'sheng', '似': 'si', '宿': 'su', '提': 'ti',
  '铁': 'tie', '头': 'tou', '系': 'xi', '相': 'xiang', '向': 'xiang', '像': 'xiang',
  '兴': 'xing', '血': 'xue', '应': 'ying', '约': 'yue', '占': 'zhan', '种': 'zhong',
  '转': 'zhuan', '追': 'zhui', '自': 'zi', '作': 'zuo', '座': 'zuo', '坐': 'zuo',
  '企': 'qi', '鹅': 'e', '鹤': 'he', '雕': 'diao', '鹰': 'ying', '鹦': 'ying',
  '鹿': 'lu', '路': 'lu', '狐': 'hu', '狸': 'li', '狮': 'shi', '虎': 'hu', '熊': 'xiong',
  '猫': 'mao', '象': 'xiang', '鲸': 'jing', '豚': 'tun', '蝶': 'die', '雀': 'que',
  '鸟': 'niao', '鱼': 'yu', '斑': 'ban', '马': 'ma', '考': 'kao', '拉': 'la',
  '乒': 'ping', '乓': 'pang', '球': 'qiu', '羽': 'yu', '毛': 'mao', '网': 'wang',
  '足': 'zu', '游': 'you', '泳': 'yong', '滑': 'hua', '拳': 'quan', '击': 'ji',
  '剑': 'jian', '射': 'she', '箭': 'jian', '棒': 'bang', '高': 'gao', '尔': 'er',
  '夫': 'fu', '冰': 'bing', '板': 'ban', '骑': 'qi', '车': 'che', '单': 'dan',
  '巴': 'ba', '东': 'dong', '京': 'jing', '纽': 'niu', '伦': 'lun', '敦': 'dun',
  '北': 'bei', '故': 'gu', '宫': 'gong', '紫': 'zi', '城': 'cheng', '开': 'kai',
  '罗': 'luo', '旧': 'jiu', '金': 'jin', '山': 'shan', '门': 'men', '桥': 'qiao',
  '圣': 'sheng', '托': 'tuo', '迪': 'di', '拜': 'bai', '哈': 'ha', '泰': 'tai',
  '姬': 'ji', '陵': 'ling', '上': 'shang', '海': 'hai', '阁': 'ge', '寺': 'si',
  '斗': 'dou', '兽': 'shou', '场': 'chang', '塔': 'ta', '歌': 'ge', '剧': 'ju', '院': 'yuan',
};

const pinyinCollator = new Intl.Collator('zh-Hans-CN-u-co-pinyin');

// Build strictly collator-sorted anchors (drop any anchor whose char sorts out of order)
const SORTED_ANCHORS = (() => {
  const valid = [];
  for (const [syllable, ch] of RAW_ANCHORS) {
    if (valid.length === 0 || pinyinCollator.compare(valid[valid.length - 1][1], ch) < 0) {
      valid.push([syllable, ch]);
    }
  }
  return valid;
})();

const CJK_RE = /[\u4e00-\u9fff]/;

/**
 * Convert a single Chinese character to its toneless Mandarin pinyin syllable.
 * @param {string} ch
 * @returns {string}
 */
export function charToPinyin(ch) {
  if (POLYPHONE_OVERRIDES[ch]) return POLYPHONE_OVERRIDES[ch];
  if (!CJK_RE.test(ch)) return ch.toLowerCase();

  let lo = 0;
  let hi = SORTED_ANCHORS.length - 1;
  let ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const cmp = pinyinCollator.compare(SORTED_ANCHORS[mid][1], ch);
    if (cmp <= 0) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return SORTED_ANCHORS[ans][0];
}

/**
 * Relaxed Mandarin syllable normalization (merges flat/retroflex and front/back nasal
 * confusions common in fast speech / regional accents: zh/z, ch/c, sh/s, ing/in, eng/en).
 */
export function relaxSyllable(syl) {
  return syl
    .replace(/^zh/, 'z')
    .replace(/^ch/, 'c')
    .replace(/^sh/, 's')
    .replace(/ing$/, 'in')
    .replace(/eng$/, 'en');
}

/**
 * Normalize text: lowercase, strip punctuation/symbols, collapse whitespace.
 */
export function normalizeText(str) {
  return String(str || '')
    .toLowerCase()
    .replace(/[《》「」『』【】""''·•—–\-.,!?;:()\[\]{}\/\\|~`@#$%^&*_+='"？。，！、；：（）]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Extract pure Chinese characters (preserving order).
 */
export function extractCjk(str) {
  return Array.from(String(str || '')).filter((c) => CJK_RE.test(c));
}

/**
 * Convert Chinese characters in a string to an array of toneless pinyin syllables.
 */
export function toPinyinSyllables(str) {
  return extractCjk(str).map(charToPinyin);
}

/**
 * Standard Levenshtein edit distance between two strings.
 */
export function editDistance(a, b) {
  if (a === b) return 0;
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

/**
 * Check if two pinyin syllables are phonetically close (same or relaxed-same or edit distance 1).
 */
function syllablesClose(a, b) {
  if (a === b) return true;
  if (relaxSyllable(a) === relaxSyllable(b)) return true;
  if (Math.min(a.length, b.length) >= 2 && editDistance(a, b) <= 1) return true;
  return false;
}

/**
 * Precompile an item's aliases for ultra-fast real-time matching on every interim transcript.
 *
 * @param {{ title: string, titleEn?: string, aliases?: string[] }} item
 */
export function compileTarget(item) {
  const rawSet = new Set();
  if (item.title) rawSet.add(item.title);
  if (item.titleEn) rawSet.add(item.titleEn);
  for (const a of item.aliases || []) {
    if (a && a.trim()) rawSet.add(a.trim());
  }

  const cjkAliases = [];
  const latinAliases = [];

  for (const raw of rawSet) {
    const cjkChars = extractCjk(raw);
    if (cjkChars.length > 0) {
      const joined = cjkChars.join('');
      const syllables = cjkChars.map(charToPinyin);
      const relaxed = syllables.map(relaxSyllable);
      cjkAliases.push({ raw, joined, syllables, relaxed });
    } else {
      const norm = normalizeText(raw);
      if (norm.length >= 2) {
        const words = norm.split(' ').filter(Boolean);
        latinAliases.push({ raw, norm, words });
      }
    }
  }

  return { cjkAliases, latinAliases };
}

/**
 * Match a single spoken/typed phrase against a compiled target.
 *
 * @param {string} transcript
 * @param {{ cjkAliases: any[], latinAliases: any[] }} compiled
 * @returns {{ matched: boolean, alias?: string, method?: string, spoken?: string }}
 */
export function matchSinglePhrase(transcript, compiled) {
  const norm = normalizeText(transcript);
  if (!norm) return { matched: false };

  const spokenCjk = extractCjk(norm);
  const spokenJoined = spokenCjk.join('');
  const spokenSyllables = spokenCjk.map(charToPinyin);
  const spokenRelaxed = spokenSyllables.map(relaxSyllable);

  // 1. Chinese exact / substring match
  for (const alias of compiled.cjkAliases) {
    if (alias.joined.length === 1) {
      // Single-char alias (e.g. "吻", "虎"): require tight framing to avoid false triggers
      if (
        spokenJoined === alias.joined ||
        (spokenJoined.length <= 5 &&
          new RegExp(`(这是|叫|是|那个|那幅|这幅|的)?${alias.joined}(啊|吧|吗|呢|呀)?$`).test(spokenJoined))
      ) {
        return { matched: true, alias: alias.raw, method: 'exact-cjk', spoken: transcript };
      }
    } else if (spokenJoined.includes(alias.joined)) {
      return { matched: true, alias: alias.raw, method: 'exact-cjk', spoken: transcript };
    }
  }

  // 2. Chinese Pinyin homophone match (exact & relaxed syllable window)
  if (spokenSyllables.length >= 2) {
    for (const alias of compiled.cjkAliases) {
      const L = alias.syllables.length;
      if (L < 2 || spokenSyllables.length < L) continue;

      for (let start = 0; start <= spokenSyllables.length - L; start++) {
        let exactCount = 0;
        let relaxedCount = 0;
        let closeCount = 0;
        for (let k = 0; k < L; k++) {
          const sp = spokenSyllables[start + k];
          const al = alias.syllables[k];
          if (sp === al) {
            exactCount++;
            relaxedCount++;
            closeCount++;
          } else if (spokenRelaxed[start + k] === alias.relaxed[k]) {
            relaxedCount++;
            closeCount++;
          } else if (syllablesClose(sp, al)) {
            closeCount++;
          }
        }

        // Exact pinyin sequence (homophones like 梦娜丽莎 -> 蒙娜丽莎, 纳罕 -> 呐喊)
        if (exactCount === L) {
          return { matched: true, alias: alias.raw, method: 'pinyin-exact', spoken: transcript };
        }
        // Relaxed consonant/nasal sequence (e.g. 蓝球/篮球, 蒙娜丽萨)
        if (L >= 2 && relaxedCount === L) {
          return { matched: true, alias: alias.raw, method: 'pinyin-relaxed', spoken: transcript };
        }
        // Fuzzy syllable match for 3+ character names (e.g. 1 misheard syllable in 4-char name)
        if (L === 3 && closeCount === 3 && relaxedCount >= 2) {
          return { matched: true, alias: alias.raw, method: 'pinyin-fuzzy', spoken: transcript };
        }
        if (L === 4 && (exactCount >= 3 || (relaxedCount >= 3 && closeCount === 4))) {
          return { matched: true, alias: alias.raw, method: 'pinyin-fuzzy', spoken: transcript };
        }
        if (L >= 5 && relaxedCount >= Math.ceil(L * 0.72) && closeCount >= Math.ceil(L * 0.8)) {
          return { matched: true, alias: alias.raw, method: 'pinyin-fuzzy', spoken: transcript };
        }
      }
    }
  }

  // 3. English / Latin word-boundary & fuzzy match
  const latinOnly = norm.replace(/[\u4e00-\u9fff]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (latinOnly.length >= 2) {
    const spokenWords = latinOnly.split(' ').filter(Boolean);
    for (const alias of compiled.latinAliases) {
      // Exact word-bounded match
      const padded = ` ${latinOnly} `;
      if (padded.includes(` ${alias.norm} `)) {
        return { matched: true, alias: alias.raw, method: 'exact-latin', spoken: transcript };
      }
      // Fuzzy sliding word window for longer English titles (>= 5 chars)
      if (alias.norm.length >= 5) {
        const W = alias.words.length;
        const maxDist = alias.norm.length >= 10 ? 2 : 1;
        for (let start = 0; start <= spokenWords.length - W; start++) {
          const candidate = spokenWords.slice(start, start + W).join(' ');
          if (Math.abs(candidate.length - alias.norm.length) <= maxDist) {
            if (editDistance(candidate, alias.norm) <= maxDist) {
              return { matched: true, alias: alias.raw, method: 'fuzzy-latin', spoken: transcript };
            }
          }
        }
      }
    }
  }

  return { matched: false };
}

/**
 * Match a list of speech-recognition alternatives (N-best) against a compiled target.
 *
 * @param {string[]} alternatives
 * @param {{ cjkAliases: any[], latinAliases: any[] }} compiled
 */
export function matchAlternatives(alternatives, compiled) {
  for (const phrase of alternatives) {
    const res = matchSinglePhrase(phrase, compiled);
    if (res.matched) return res;
  }
  return { matched: false };
}
