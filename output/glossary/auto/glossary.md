![](images/ec7e71ef17f8f1226aa4edad61a9d2d7ce1c2c0ac236d413574714900f549f36.jpg)

complex(3, 5)

![](images/5eb0438f33fd4e9f0d830f609d5d1ec880a8ae1ca44c6d5c024124230153f319.jpg)

![](images/bdaecda13a54679e5f248e2cc75366b09c382f76df385461da1277998c96f696.jpg)

![](images/ba1397b7d36f98557b394b773b1cd2b7359200ee9cabee56c79af04fda59e745.jpg)

![](images/6839914bb96f214dd540ef0a0af0492500eb70b584e3d05ac2ceea1786e2a67a.jpg)

![](images/991726c9d8345f196c771bcdde8bd1d5c04930556b90beada735d139f7d606a2.jpg)

![](images/89f621b72cde0661ca58841e7fd98f2ba80beef490cfb24a9345d577c554ba7d.jpg)

# ■

def f(arg):   
...   
$\boldsymbol { \mathsf { f } } =$ staticmethod(f) $@$ staticmethod   
def f(arg):

![](images/16cd64ca24ae1ff3c66555d89d9b32be2cc31f24cacf8b5a6f54ab0649b8269e.jpg)

![](images/2c3c7d113b5ea8c09a40784c94f5d6bda96580f0d051ebd46fd13d1fb5fd588d.jpg)

![](images/a08c1e976f97dd05be833c292faf9e5c52a98615f83db3bf2d13a1b5d9374715.jpg)

# ■■■■ "int" ■:

def sum_two_numbers(a: int, b: int) $\mathbf { \bar { \Pi } }$ int: return $\mathsf { a } + \mathsf { b }$

![](images/9f194be2f91081af6b6c765a11527b9b050fd019b5e5c6e168dfa01ef60c58f3.jpg)

■■ \*variable annotation\* ■ \*\*PEP $4 8 4 ^ { \star \star }$ ■■■■■

![](images/bbad17824f921c128199c1829dd9401a2d7d09e8d8a2be439acf1115bb591f8e.jpg)

__future__

future ■■, "from __future__ import <feature>" ■■■■■■■■■

# ■ ■

$> > >$ import __future_   
>>> __future__.division   
_Feature((2, 2, 0, 'alpha', 2), (3, 0, 0, 'alpha', 0), 8192)

garbage collection -- ■■■■ $> > >$ sum(i\*i for i in range(10)) # ■■■ 0, 1, 4, ... 81 ■■ 285

![](images/fa25b88802412d82b0e24358a305dcfbbcd61841c8e7827cbf535ff391b2e073.jpg)

generic function -- ■■■■

![](images/b273430cd2179223a882c6991bcefc380639a8f9c2c5c255f3545bd9ec29b229.jpg)

![](images/627d394826d1d5d38646fb6607d29ebf2fdea929ce2afe5eddc94e00e39b1d2f.jpg)

![](images/4fb6dcc4d30aaf1b2bba5a4c154d66bbeb61d5d3d5b6d4e8a777278424fa0372.jpg)

![](images/157500db712aa1067cf847f0a249f6983ce1cab8f426d13ced627f809ba4e5df.jpg)

![](images/7a60daa58a9df7ad5ac0607a5ca508602c4fb978506c3657c69bf09dd7bc5881.jpg)

>>> sys.float_info[1] # ■■■■   
1024   
>>> sys.float_info.max_exp # ■■■■■■   
1024   
>>> isinstance(sys.float_info, tuple) # ■■■■

![](images/b9c71a1c8927a081cc4430c89e55988b5d3b72b8a038f6d126b8512b4583b6f9.jpg)

![](images/0a354a47ee1f33fe3bb7a3e42b29a6f8ade3ba7eb8be2cc231783c00f8e67493.jpg)

![](images/54829218691dee974ac654dfc89f5f7ef0cd3e2c17b6950018f9504395711dff.jpg)

Python 3000

Pythonic

![](images/1667691c44221f5288d226eee258be9a3d275d6951f7f2deba1c3e0aa16101f7.jpg)

for i in range(len(food)): print(food[i])

■■■■■■■ Pythonic ■■■■■■■:

for piece in food: print(piece)

qualified name -- ■■■■

■■■■ \*\*PEP 3155\*\*■■■■■■■■ ■■■■:

$> > >$ class C:   
... class D:   
... def meth(self):   
... pass   
$> > > { \mathsf { C } }$ .__qualname   
'C'   
$> > > 0 . 0$ .__qualname   
'C.D'   
$> > >$ C.D.meth.__qualname   
'C.D.meth'

# ■■■ ■ ■■■■■\* ■ ■■■ ■■■■■ "email.mime.text":

$> > >$ import email.mime.text >>> email.mime.text.__name_ 'email.mime.text'

![](images/51c435c14bd1fcd712277534231ff5002860b22ff62603bf6d6dff55660a8aca.jpg)

![](images/f1a1259cd3059544b5832e8b1a20a4b644df8d79807789a9bbda72f19f799b9f.jpg)

![](images/5f6d67e6c6c0302c0deea232edfa62084be479034d447c22b5ef88deda3dc04b.jpg)

token -- ■■

![](images/76adac4267e8161a3339ef401a0a7ef47c101c65ae581576980fbe991525c89f.jpg)

def remove_gray_shades(   
colors: list[tuple[int, int, int]]) $\mathbf { \bar { \Pi } }$ list[tuple[int, int, int]]:   
pass

![](images/be13b21d6c6cbc2e02464d824b05ce2d3a1bab7c42faa7eb86efc59b9504bc2c.jpg)

Color $=$ tuple[int, int, int]

def remove_gray_shades(colors: list[Color]) $\mathbf { \bar { \Pi } }$ list[Color]: pass

■■ "typing" ■ \*\*PEP $4 8 4 ^ { \star \star }$ ■■■■

![](images/65487ba30ae8e96ecd43c179693d57d9ad6d195cf3646e5309a9a19892cfa5ae.jpg)