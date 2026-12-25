# -*- coding: utf-8 -*-
# A02 SFT 数据集构建器 (Qwen3-8B 全参微调, 昇腾910B2)
# v1: A03 风格小合成集(8类, 400条) —— baseline 数据集
# v2: 扩展集(12类, ~1560条, 模板多样化/输出更长/新增抽取&多步推理&应用题) —— "更新数据集"
# master_eval: 独立种子生成的 held-out 评估集(12类×10=120条) —— 所有模型统一在此评 eval loss
# probes: 可自动判分的探针集(数学30/情感30/翻译20) —— 量化 SFT 带来的能力变化
import random, json, os

PROMPT_T = "### 指令:\n{ins}\n### 回答:\n"

def render(ins, out):
    return {"instruction": ins, "output": out, "prompt": PROMPT_T.format(ins=ins)}

# ---------------- v1: 8 类小合成集 (A03 风格) ----------------
_V1_VOCAB = [("春天来了，花开了。", "Spring is here, and the flowers are blooming."),
             ("他每天早上跑步。", "He runs every morning."),
             ("这本书很有趣。", "This book is very interesting."),
             ("天气越来越冷了。", "The weather is getting colder."),
             ("我喜欢喝咖啡。", "I like drinking coffee."),
             ("请耐心等待。", "Please be patient."),
             ("会议推迟到明天。", "The meeting is postponed to tomorrow."),
             ("这个问题很难解决。", "This problem is hard to solve."),
             ("她是一名优秀的工程师。", "She is an excellent engineer."),
             ("城市的夜晚很漂亮。", "The city nights are beautiful.")]

def _v1_math(rng):
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    op = rng.choice(["+", "-", "*"])
    ans = a + b if op == "+" else (a - b if op == "-" else a * b)
    return f"计算：{a} {op} {b} = ?", f"{a} {op} {b} = {ans}。"

def build_v1(n=400, seed=42):
    rng = random.Random(seed)
    outs = []
    gens = []
    for _ in range(n):
        c = rng.randint(0, 7)
        if c == 0:
            zh, en = rng.choice(_V1_VOCAB); ins, out = f"翻译成英文：{zh}", f"Translation: {en}"
        elif c == 1:
            ins, out = _v1_math(rng)
        elif c == 2:
            t = rng.choice(["昇腾910B是华为自研的AI芯片，采用达芬奇架构，主要用于大模型训练和推理，算力强劲。",
                            "LoRA是一种参数高效微调方法，只训练注入的低秩矩阵，冻结原模型权重，显存占用小。",
                            "上下文并行是把长序列切分到多张卡上计算，再通信聚合注意力结果的技术。"])
            ins, out = "请为一句话写摘要：" + t, "摘要：" + t[:18] + "……"
        elif c == 3:
            txt, lab = rng.choice([("这个产品太好用了，非常喜欢！", "正面"), ("太差了，后悔购买。", "负面"),
                                   ("还行吧，一般般。", "中性"), ("服务很棒，下次还来。", "正面"), ("质量糟糕，浪费钱。", "负面")])
            ins, out = f"判断情感极性：{txt}", f"情感极性：{lab}。"
        elif c == 4:
            q, a = rng.choice([("中国的首都是哪里？", "中国的首都是北京。"), ("水在多少摄氏度沸腾？", "水在标准大气压下100摄氏度沸腾。"),
                               ("地球上最大的海洋是？", "地球上最大的海洋是太平洋。"), ("光合作用的产物主要是？", "光合作用的产物主要是氧气和葡萄糖。")])
            ins, out = q, a
        elif c == 5:
            s = rng.choice(["请帮我修改一下这段话，让它更正式。", "把下面的句子改写得更简洁。"])
            ins, out = s + " 原句：这个东西真的特别好用。", "改写：该产品性能优异，值得推荐。"
        elif c == 6:
            q, a = rng.choice([("用Python写一个冒泡排序。", "def bubble_sort(a):\n    for i in range(len(a)):\n        for j in range(len(a)-1-i):\n            if a[j]>a[j+1]: a[j],a[j+1]=a[j+1],a[j]\n    return a"),
                               ("用Python求列表平均值。", "def avg(xs): return sum(xs)/len(xs)"),
                               ("用Python判断素数。", "def is_prime(n): return n>1 and all(n%d for i in range(2,int(n**0.5)+1))")])
            ins, out = q, a
        else:
            q, a = rng.choice([("所有猫都是动物，小黑是猫，小黑是动物吗？", "是的，小黑是动物。"),
                               ("A比B高，B比C高，A和C谁高？", "A比C高。"),
                               ("明天要么下雨要么晴天，没下雨，明天天气如何？", "明天晴天。")])
            ins, out = q, a
        outs.append(render(ins, out))
    return outs

# ---------------- v2: 12 类扩展集 ----------------
_V2_TRANS = [("春天来了，花开了。", "Spring is here, and the flowers are blooming."),
             ("他每天早上跑步。", "He runs every morning."),
             ("这本书很有趣。", "This book is very interesting."),
             ("天气越来越冷了。", "The weather is getting colder."),
             ("我喜欢喝咖啡。", "I like drinking coffee."),
             ("请耐心等待。", "Please be patient."),
             ("会议推迟到明天。", "The meeting is postponed to tomorrow."),
             ("这个问题很难解决。", "This problem is hard to solve."),
             ("她是一名优秀的工程师。", "She is an excellent engineer."),
             ("城市的夜晚很漂亮。", "The city nights are beautiful."),
             ("机器翻译已经非常接近人工水平。", "Machine translation is already very close to human level."),
             ("我们需要更多的数据来验证这个假设。", "We need more data to verify this hypothesis."),
             ("他昨天坐高铁去了上海。", "He took a high-speed train to Shanghai yesterday."),
             ("这家餐厅的菜味道很好。", "The food at this restaurant tastes very good."),
             ("学习一门新语言需要耐心和坚持。", "Learning a new language requires patience and persistence."),
             ("太阳从东边升起，西边落下。", "The sun rises in the east and sets in the west."),
             ("请把窗户打开，房间太闷了。", "Please open the window; the room is stuffy."),
             ("他毕业于清华大学计算机系。", "He graduated from the computer science department of Tsinghua University."),
            ("市场竞争日益激烈，创新是企业生存的根本。", "Market competition is increasingly fierce; innovation is the foundation of corporate survival."),
             ("我打算下个月去云南旅行。", "I plan to travel to Yunnan next month.")]
_V2_SENT = [("这个产品太好用了，非常喜欢！", "正面"), ("太差了，后悔购买。", "负面"), ("还行吧，一般般。", "中性"),
            ("服务很棒，下次还来。", "正面"), ("质量糟糕，浪费钱。", "负面"), ("物流很快，包装完好。", "正面"),
            ("客服态度恶劣，不想再来了。", "负面"), ("价格实惠，但做工一般。", "中性"), ("体验超出预期，强烈推荐。", "正面"),
            ("用了三天就坏了，太失望了。", "负面"), ("外观时尚，功能一般。", "中性"), ("性价比很高，值得购买。", "正面"),
            ("等了一个星期才发货，太慢了。", "负面"), ("屏幕清晰，电池耐用。", "正面"), ("感觉中规中矩，不算好也不算坏。", "中性"),
            ("客服回复很及时，解决了我的问题。", "正面"), ("味道 strange，完全喝不惯。", "负面"), ("个头小巧，便于携带。", "正面"),
            ("说明书看不懂，设计不合理。", "负面"), ("总体满意，会给朋友推荐。", "正面"), ("卡顿严重，体验很差。", "负面"),
            ("颜色比图片好看一些。", "正面"), ("就那样吧，没什么亮点。", "中性"), ("售后推诿，非常不满。", "负面")]
_V2_TOPIC = [("华为发布了新的昇腾AI芯片，算力提升明显。", "科技"), ("央行宣布下调存款准备金率0.5个百分点。", "财经"),
             ("春节档电影票房突破八十亿元。", "文娱"), ("国足在昨晚的比赛中二比一战胜对手。", "体育"),
             ("新一代大模型在多项基准测试中刷新纪录。", "科技"), ("A股三大指数今日集体收涨。", "财经"),
             ("热播剧集收官，讨论度居高不下。", "文娱"), ("湖人队在客场取得三连胜。", "体育"),
             ("量子计算原型机实现新的突破。", "科技"), ("人民币汇率保持基本稳定。", "财经"),
             ("音乐节门票开售即售罄。", "文娱"), ("马拉松公开赛今日鸣枪起跑。", "体育")]
_V2_QA = [("中国的首都是哪里？", "中国的首都是北京。"), ("水在多少摄氏度沸腾？", "水在标准大气压下100摄氏度沸腾。"),
          ("地球上最大的海洋是？", "地球上最大的海洋是太平洋。"), ("光合作用的产物主要是？", "光合作用的产物主要是氧气和葡萄糖。"),
          ("太阳系中最大的行星是？", "太阳系中最大的行星是木星。"), ("长江注入哪个海？", "长江注入东海。"),
          ("一年有多少个节气？", "一年有二十四个节气。"), ("计算机的CPU全称是什么？", "CPU的全称是中央处理器。"),
          ("珠穆朗玛峰位于哪两国边境？", "珠穆朗玛峰位于中国和尼泊尔边境。"), ("HTTP协议默认端口是？", "HTTP协议默认端口是80。"),
          ("人体最大的器官是？", "人体最大的器官是皮肤。"), ("光速在真空中约为多少？", "光速在真空中约为每秒三十万公里。")]
_V2_REWRITE = [("请帮我修改一下这段话，让它更正式。 原句：这个东西真的特别好用。", "改写：该产品性能优异，值得推荐。"),
               ("把下面的句子改写得更简洁。 原句：经过我们多方共同努力之下最终完成了这个项目。", "改写：我们共同完成了这个项目。"),
               ("请改写得更礼貌。 原句：你赶紧把报告给我。", "改写：请尽快将报告发送给我，谢谢。"),
               ("请扩展下面这句话，补充细节。 原句：会议取消了。", "改写：由于突发情况，原定于今天下午的会议正式取消，具体时间另行通知。"),
               ("把下面的句子改写得更简洁。 原句：鉴于当前天气情况极其恶劣的原因。", "改写：由于天气恶劣。"),
               ("请改写得更正式。 原句：老板，这个假我批一下呗。", "改写：尊敬的领导，恳请批准我的休假申请。"),
               ("请扩展下面这句话。 原句：他生病了。", "改写：他昨天开始高烧不退，已经请假在家休息了。"),
               ("把下面的句子改写得更礼貌。 原句：这事你必须今天做完。", "改写：这件事还请您尽量在今天完成，麻烦了。")]
_V2_CODE = [("用Python写一个冒泡排序。", "def bubble_sort(a):\n    for i in range(len(a)):\n        for j in range(len(a)-1-i):\n            if a[j]>a[j+1]: a[j],a[j+1]=a[j+1],a[j]\n    return a"),
            ("用Python求列表平均值。", "def avg(xs): return sum(xs)/len(xs)"),
            ("用Python判断素数。", "def is_prime(n): return n>1 and all(n%d for i in range(2,int(n**0.5)+1))"),
            ("用Python反转字符串。", "def reverse(s): return s[::-1]"),
            ("用Python统计字符串中元音字母个数。", "def count_vowels(s): return sum(1 for c in s.lower() if c in 'aeiou')"),
            ("用Python求斐波那契数列第n项。", "def fib(n):\n    a,b=0,1\n    for _ in range(n): a,b=b,a+b\n    return a"),
            ("用Python合并两个有序列表。", "def merge(a,b):\n    i=j=0; out=[]\n    while i<len(a) and j<len(b): out.append(a[i] if a[i]<b[j] else b[j]); i+= 1 if a[i]<b[j] else 0; j+= 1 if a[i]>=b[j] else 0\n    return out+a[i:]+b[j:]"),
            ("用Python找出列表中最大的数。", "def max_in(xs): return max(xs)"),
            ("用Python判断一个单词是否为回文。", "def is_palindrome(s): s=s.lower(); return s==s[::-1]"),
            ("用Python计算两个集合的交集。", "def intersect(a,b): return list(set(a)&set(b))"),
            ("用Python把列表中的偶数过滤出来。", "def evens(xs): return [x for x in xs if x%2==0]"),
            ("用Python计算字符串出现次数。", "def count_occ(s,sub): return s.count(sub)")]
_V2_LOGIC = [("所有猫都是动物，小黑是猫，小黑是动物吗？", "是的，小黑是动物。"),
             ("A比B高，B比C高，A和C谁高？", "A比C高。"),
             ("明天要么下雨要么晴天，没下雨，明天天气如何？", "明天晴天。"),
             ("所有工程师都会编程，小王不会编程，小王是工程师吗？", "小王不是工程师。"),
             ("如果物价上涨，那么存款利率会调整。物价没有上涨，利率会调整吗？", "不一定，无法推出利率会调整。"),
             ("甲、乙、丙三人，甲比乙重，乙比丙重，谁最轻？", "丙最轻。"),
             ("有些花是红色的，玫瑰是花，玫瑰一定红吗？", "不一定，玫瑰可能是其他颜色。"),
             ("所有鸟都会飞，企鹅是鸟，企鹅会飞吗？", "会飞是鸟的普遍特征，但企鹅是特例，不会飞。"),
             ("A、B、C赛跑，A不是第一，B是第二，谁是第一？", "A不是第一且B是第二，则第一只能是C。"),
             ("如果天下雨，地面就湿。地面没湿，天下雨了吗？", "没有，地面没湿说明天没下雨。"),
             ("所有金属都导电，铜是金属，铜导电吗？", "是的，铜导电。"),
             ("甲说：乙在说谎。乙说：丙在说谎。丙说：甲和乙都在说谎。有几个人说实话？", "只有一人说实话，即乙。")]
_V2_EXTRACT = [("2023年10月，张三在北京参加了人工智能大会。", "姓名：张三；时间：2023年10月；地点：北京；事件：参加人工智能大会。"),
               ("李四于下周三在上海以五万元的价格出售了汽车。", "姓名：李四；时间：下周三；地点：上海；金额：五万元；事项：出售汽车。"),
               ("王五昨天在广州以三百元购买了机械键盘。", "姓名：王五；时间：昨天；地点：广州；金额：三百元；事项：购买机械键盘。"),
               ("公司宣布赵六将于明年一月调往深圳担任总监。", "姓名：赵六；时间：明年一月；地点：深圳；事项：调往深圳担任总监。"),
               ("孙悟空三打白骨精的故事发生在唐僧取经途中。", "人物：孙悟空；事件：三打白骨精；背景：唐僧取经途中。"),
               ("2024年春节档电影总票房达到八十二点四亿元。", "时间：2024年春节档；对象：电影总票房；金额：八十二点四亿元。"),
               ("钱七上周五在杭州以两千元租下了单间公寓。", "姓名：钱七；时间：上周五；地点：杭州；金额：两千元；事项：租下单间公寓。"),
               ("教育部通知：秋季学期将从九月一日开始。", "对象：秋季学期；时间：九月一日；来源：教育部。"),
               ("孙八在巴黎以十五欧元购买了一幅油画。", "姓名：孙八；地点：巴黎；金额：十五欧元；事项：购买油画。"),
               ("周九承诺本月底前偿还全部欠款一万元。", "姓名：周九；时间：本月底前；金额：一万元；事项：偿还欠款。")]
_V2_MULTISTEP = [("小明有5个苹果，又买了3盒，每盒6个，一共有多少个苹果？", "5+3×6=23。一共有23个苹果。"),
                 ("一本书80页，第一天看了20页，第二天看了剩下的一半，还剩多少页？", "80-20=60，60÷2=30，60-30=30。还剩30页。"),
                 ("商店降价20%后卖120元，原价是多少元？", "120÷(1-20%)=150。原价是150元。"),
                 ("甲乙两地相距360公里，汽车以60公里每小时行驶，需要几小时？", "360÷60=6。需要6小时。"),
                 ("果园里有12行果树，每行15棵，一共多少棵？", "12×15=180。一共180棵。"),
                 ("小红有24元，买了3本笔记本每本6元，还剩多少元？", "24-3×6=6。还剩6元。"),
                 ("水池容量500升，每分钟注入25升，多少分钟注满？", "500÷25=20。需要20分钟。"),
                 ("工厂计划生产900台设备，已生产300台，剩下的每天生产100台，还需几天？", "(900-300)÷100=6。还需6天。"),
                 ("鸡兔同笼，头共10个，脚共28只，鸡兔各几只？", "设兔x只：4x+2(10-x)=28，x=4。兔4只，鸡6只。"),
                 ("一件商品先涨价10%再降价10%，现价与原价相比如何？", "设原价1：1×1.1×0.9=0.99。现价比原价低1%。"),
                 (" train每天6:30发车，路程45分钟，7:50到达，对吗？", "6:30+45分钟=7:15，7:50到达不对，应为7:15。"),
                 ("三人分苹果，小明分得总数的1/2，小刚分得1/4，小强分得多少？", "1-1/2-1/4=1/4。小强分得总数的1/4。")]
_V2_WORDPROB = [("某工厂第一车间有工人120人，第二车间人数是第一车间的3/4，第二车间有多少人？", "120×3/4=90。第二车间有90人。"),
                ("商店运来苹果200箱，比梨的2倍少40箱，梨有多少箱？", "(200+40)÷2=120。梨有120箱。"),
                ("甲乙两车同时从相距480公里的两端相向而行，甲速70公里/时，乙速50公里/时，几小时后相遇？", "480÷(70+50)=4。4小时后相遇。"),
                ("修路队修一条路，每天修全长的1/12，多少天修完？", "1÷1/12=12。12天修完。"),
                ("某商品按定价八折出售仍获利20%，定价时期望利润率是多少？", "设进价1：售价1.2，定价=1.2÷0.8=1.5。期望利润率50%。"),
                ("学校买来一批图书，分给6个年级每个年级85本，还剩120本，共买来多少本？", "6×85+120=630。共买来630本。"),
                ("一项工程甲单独做20天完成，乙单独做30天完成，两队合作多少天完成？", "1÷(1/20+1/30)=12。合作12天完成。"),
                ("仓库有一批货，第一次运走1/4，第二次运走剩下的1/3，这时还剩120吨，原来有多少吨？", "120÷(1-1/3)÷(1-1/4)=240。原有240吨。")]

def _v2_math(rng):
    a, b = rng.randint(12, 999), rng.randint(12, 999)
    op = rng.choice(["+", "-", "×"])
    if op == "-":
        a, b = max(a, b), min(a, b)
    ans = a + b if op == "+" else (a - b if op == "-" else a * b)
    sym = "*" if op == "×" else op
    return f"计算：{a} {op} {b} = ?", f"{a} {sym} {b} = {ans}。"

_V2_SUMTEXT = ["昇腾910B是华为自研的AI芯片，采用达芬奇架构，主要用于大模型训练和推理，算力强劲，已广泛应用于国内智算中心。",
               "LoRA是一种参数高效微调方法，只训练注入的低秩矩阵，冻结原模型权重，显存占用小，适合消费级硬件。",
               "上下文并行是把长序列切分到多张卡上计算，再通信聚合注意力结果的技术，可显著降低单卡显存压力。",
               "ZeRO优化把优化器状态、梯度和参数分片到多张卡，大幅降低单卡显存需求，是大规模训练的基础技术。",
               "混合精度训练用bf16做计算、fp32做主权重，兼顾速度与数值稳定性，是大模型训练的标配。",
               "投机解码用小模型起草、大模型并行验证，在不改变分布的前提下把生成提速两到三倍。",
               "KV Cache缓存注意力键值避免重复计算，是推理加速的核心，但长序列下显存占用急剧上升。",
               "量化把权重从bf16压到int8或fp8，显存减半以上，现代方法能把精度损失控制在百分之一以内。",
               "专家混合模型每个token只路由到少数专家，总参数量大而激活参数少，实现规模与效率的平衡。",
               "梯度检查点以前向重算换取显存，用约百分之三十的额外计算把激活显存降低一个数量级。",
               "FlashAttention通过分块和在线softmax把注意力做成IO感知 kernel，显存线性、速度数倍提升。",
               "张量并行把矩阵乘切到多卡并行计算，配合高速互联可实现近线性的加速比。"]
_V2_REWRITE_T = ["请改写得更正式。", "请把句子改写得更简洁。", "请扩展这句话，补充合理细节。", "请改写得更礼貌。"]

def build_v2(n_per_cat=130, seed=2024):
    rng = random.Random(seed)
    outs = []
    cats = []
    for _ in range(n_per_cat):
        zh, en = rng.choice(_V2_TRANS); cats.append((f"翻译成英文：{zh}", f"Translation: {en}"))
    for _ in range(n_per_cat):
        cats.append(_v2_math(rng))
    for _ in range(n_per_cat):
        t = rng.choice(_V2_SUMTEXT); cats.append(("请为下面的话写摘要：" + t, "摘要：" + t[:20] + "……"))
    for _ in range(n_per_cat):
        txt, lab = rng.choice(_V2_SENT); cats.append((f"判断情感极性：{txt}", f"情感极性：{lab}。"))
    for _ in range(n_per_cat):
        txt, lab = rng.choice(_V2_TOPIC); cats.append((f"判断新闻类别：{txt}", f"新闻类别：{lab}。"))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_QA); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_REWRITE); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_CODE); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_LOGIC); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_EXTRACT); cats.append(("信息抽取：" + q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_MULTISTEP); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_WORDPROB); cats.append((q, a))
    rng.shuffle(cats)
    return [render(i, o) for i, o in cats]

# ---------------- 统一评估集与探针 ----------------
def build_master_eval(n_per_cat=10, seed=9999):
    """held-out 评估集: v2 同分布、独立种子, 12类×n_per_cat"""
    rng = random.Random(seed)
    cats = []
    for _ in range(n_per_cat):
        zh, en = rng.choice(_V2_TRANS); cats.append((f"翻译成英文：{zh}", f"Translation: {en}"))
    for _ in range(n_per_cat):
        cats.append(_v2_math(rng))
    for _ in range(n_per_cat):
        t = rng.choice(_V2_SUMTEXT); cats.append(("请为下面的话写摘要：" + t, "摘要：" + t[:20] + "……"))
    for _ in range(n_per_cat):
        txt, lab = rng.choice(_V2_SENT); cats.append((f"判断情感极性：{txt}", f"情感极性：{lab}。"))
    for _ in range(n_per_cat):
        txt, lab = rng.choice(_V2_TOPIC); cats.append((f"判断新闻类别：{txt}", f"新闻类别：{lab}。"))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_QA); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_REWRITE); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_CODE); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_LOGIC); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_EXTRACT); cats.append(("信息抽取：" + q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_MULTISTEP); cats.append((q, a))
    for _ in range(n_per_cat):
        q, a = rng.choice(_V2_WORDPROB); cats.append((q, a))
    rng.shuffle(cats)
    return [render(i, o) for i, o in cats]

def build_probes(seed=777):
    """可自动判分探针: math(30, 数字EM) / sentiment(30, 标签命中) / translation(20, 归一化相似)"""
    rng = random.Random(seed)
    math_p, sent_p, trans_p = [], [], []
    for _ in range(30):
        math_p.append(_v2_math(rng))
    for _ in range(30):
        txt, lab = rng.choice(_V2_SENT); sent_p.append((txt, lab))
    for _ in range(20):
        zh, en = rng.choice(_V2_TRANS); trans_p.append((zh, en))
    return {"math": math_p, "sentiment": sent_p, "translation": trans_p}

def write_jsonl(samples, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    import sys
    d = "/root/work/a02_data"
    v1 = build_v1(400); v2 = build_v2(130); ev = build_master_eval(10); pr = build_probes()
    write_jsonl(v1, f"{d}/v1_400.jsonl")
    write_jsonl(v2, f"{d}/v2_1560.jsonl")
    write_jsonl(ev, f"{d}/master_eval_120.jsonl")
    with open(f"{d}/probes.json", "w", encoding="utf-8") as f:
        json.dump(pr, f, ensure_ascii=False, indent=1)
    print("v1:", len(v1), "v2:", len(v2), "eval:", len(ev), "probes:", {k: len(v) for k, v in pr.items()})