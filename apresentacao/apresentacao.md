---
marp: true
theme: default
paginate: true
math: katex
size: 16:9
style: |
  section { font-size: 24px; }
  h1 { font-size: 40px; }
  h2 { font-size: 32px; }
  table { font-size: 20px; }
  .small { font-size: 18px; }
  .cols { display: flex; gap: 1.2em; align-items: center; }
  .cols > div { flex: 1; }
  .cols > div:first-child { font-size: 21px; }
---

<!-- _paginate: false -->

# Forma de gotas pendentes como um problema de otimização

**Otimização Não Linear · Trabalho final**

Método do tiro, SLSQP e lagrangiano aumentado

Gabriel Inumaru Esteves · Kainã Alves Tureso · Matheus Spinelli de Paiva · Pedro Luís Anghievisck

---

## Problema e objetivos

Uma gota de água pende de um bico de raio $a = 1$ mm. A forma de equilíbrio equilibra a **tensão superficial** (reduz a área) e a **gravidade** (puxa o líquido para baixo).

Duas formulações equivalentes:

1. **EDO de Young–Laplace** ao longo do perfil, resolvida pelo método do tiro: é a referência;
2. **Mínimo da energia** com o volume fixo: um problema de otimização não linear com uma restrição de igualdade.

Objetivos: resolver (2) com o **SLSQP** e com o **lagrangiano aumentado**, conferir forma e pressão contra (1), medir convergência e custo, e levar a formulação a **3D** (bico quadrado, parede).

---

## Física: Young–Laplace e hidrostática

$$\Delta p = \gamma\left(\frac{1}{R_1} + \frac{1}{R_2}\right) = \gamma\kappa, \qquad \Delta p(z) = \Delta p_0 - \Delta\rho\, g\, z$$

Com o raio $a$ do bico como escala ($\hat r = r/a$, $\hat z = z/a$, $\hat V = V/a^3$):

| | Definição | Papel |
|---|---|---|
| $A = \dfrac{a\,\Delta p_0}{\gamma}$ | pressão no ápice | parâmetro de tiro |
| $B = \dfrac{\Delta\rho\, g\, a^2}{\gamma}$ | número de Bond | dado: $B = 0{,}134753$ |

Água a 20 °C: $\gamma = 0{,}0728$ N/m, $\Delta\rho = 1000$ kg/m³, $g = 9{,}81$ m/s².

---

## Referência: EDO do perfil e método do tiro

Perfil $(r(s), z(s))$ pelo arco $s$ a partir do ápice, $\theta$ o ângulo da tangente:

$$r' = \cos\theta,\quad z' = \sin\theta,\quad \theta' = A - Bz - \frac{\sin\theta}{r},\quad V' = \pi r^2\sin\theta,\quad S' = 2\pi r$$

- No ápice, $\sin\theta/r = 0/0$: começamos em $s = \varepsilon$ com a série
  $r \approx \varepsilon - \frac{A^2\varepsilon^3}{24}$, $z \approx \frac{A\varepsilon^2}{4}$, $\theta \approx \frac{A\varepsilon}{2} - \frac{AB\varepsilon^3}{16}$.
- RK4 com passo $\Delta s = 0{,}001$ até $s = 5\pi$; cada cruzamento de $r = 1$ é uma gota.
- **Tiro:** a secante ajusta $A$ até $\hat V(A) = \hat V_0$ (tolerância $10^{-10}$).

---

## Família de gotas e volume máximo

![h:400](figuras-apresentacao/01-familia-tiro.png) ![h:400](figuras-apresentacao/02-curva-VA.png)

<div class="small">

Volume máximo $\hat V^* = 35{,}394862$ em $A^* = 1{,}1972112$, na 3ª interseção: cerca de **35,4 µL**. Pressão máxima $A_{max} = 2{,}0461446$ em $\hat V = 2{,}1722$, onde as duas primeiras interseções se fundem.

</div>

---

## Formulação variacional

Energia de superfície mais energia potencial, com $z$ medido a partir do plano do bico:

$$E = \gamma\,\text{Área}(S) + \int_\Omega \Delta\rho\, g\, z\, dV$$

Pelo teorema da divergência, as integrais ficam só sobre a superfície livre (no disco do bico $z = 0$):

$$\hat E = \hat{\mathcal A} + \frac{B}{2}\int_S \hat z^2\, n_z\, d\hat{\mathcal A}, \qquad \hat V = \frac13\int_S \hat{\mathbf x}\cdot\mathbf n\, d\hat{\mathcal A}$$

**Problema:** dado $\hat V_0 > 0$, minimizar $\hat E(S)$ entre as superfícies presas à borda do bico, sujeito a $\hat V(S) = \hat V_0$.

---

## O multiplicador de Lagrange é a pressão

Para um deslocamento normal $\delta n$: $\delta\hat{\mathcal A} = \int \hat\kappa\,\delta n$, $\;\delta(\text{pot.}) = \int B\hat z\,\delta n$, $\;\delta\hat V = \int \delta n$.

Lagrange: $\delta\hat E = \hat\lambda\,\delta\hat V$ para todo $\delta n$, ou seja,

$$\hat\kappa + B\hat z = \hat\lambda \quad \text{em toda a superfície livre}$$

que é Young–Laplace com hidrostática. No ápice, $\hat z = -\hat d$ e $\hat\kappa = A$:

$$\boxed{\;\hat\lambda = A - B\hat d\;}$$

o multiplicador é a **diferença de pressão no plano do bico**. Com a energia dividida por $\pi$, comparamos $\hat\lambda = (A - B\hat d)/\pi$.

---

## Discretização: poligonal sobre espinhas

<div class="cols">
<div>

- $N$ pontos, de $P_0 = (1, 0)$ (fixo) até o eixo.
- Partida: calota esférica com o volume $\hat V_0$ (começa **viável**).
- Cada ponto anda na reta que o liga ao centro $c$:
  $P_i(x) = P_i^0 + x_i\,(P_i^0 - c)$.
- Cada segmento gira e gera um tronco de cone: energia e volume são **polinômios** dos extremos, com gradiente exato.

$$\min_{x}\; \frac{\hat E(x)}{\pi}\;\; \text{s.a.}\;\; \hat V(x) = \hat V_0,\;\; x_0 = 0,\;\; x_i \ge -1 + 10^{-8}$$

</div>
<div>

![h:440](figuras-apresentacao/00-espinhas.png)

</div>
</div>

---

## SLSQP: Newton nas condições KKT

As condições KKT $\nabla f + J_h^{\mathsf T}\lambda = 0$, $h = 0$ formam um sistema não linear. Um passo de Newton:

$$\begin{bmatrix} H_k & J_h^{\mathsf T} \\ J_h & 0 \end{bmatrix}\begin{bmatrix} p_k \\ \lambda_{k+1} \end{bmatrix} = -\begin{bmatrix} \nabla f(x_k) \\ h(x_k) \end{bmatrix}, \qquad H_k = \nabla^2_{xx}\mathcal L$$

é exatamente o KKT do subproblema quadrático

$$\min_p\; \nabla f_k^{\mathsf T} p + \tfrac12\, p^{\mathsf T} H_k\, p \quad \text{s.a.} \quad h_k + J_h\, p = 0,\quad g_k + J_g\, p \le 0$$

que dá a direção, os novos multiplicadores e o conjunto ativo de uma vez.

---

## SLSQP: as peças

- **Hessiana:** BFGS amortecido de Powell ($B_0 = I$), que mantém $B_k \succ 0$ mesmo com $s_k^{\mathsf T}y_k < 0$:
  $r_k = \theta_k y_k + (1 - \theta_k) B_k s_k$.
- **Mínimos quadrados:** com $B_k = LDL^{\mathsf T}$, o subproblema vira $\min \tfrac12\lVert D^{1/2}L^{\mathsf T}p + D^{-1/2}L^{-1}\nabla f\rVert^2$ com restrições lineares (Lawson–Hanson, NNLS).
- **Busca linear** na função de mérito $\ell_1$:
  $\phi(x;\rho) = f + \sum_j \rho_j\lvert h_j\rvert + \sum_j \rho_j \max(0, g_j)$.
- **Na gota:** gradiente exato e energia escalada por $s = 0{,}01$. Sem a escala, o primeiro passo (com $B_0 = I$) levava o volume de 20 para 35,4.

---

## SLSQP no Exemplo 5.8 (Martins e Ning)

<div class="cols">
<div>

$$\min\; x_1 + 2x_2 \quad \text{s.a.} \quad \frac{x_1^2}{4} + x_2^2 - 1 = 0$$

- Partindo de $(0, 0)$ não dá: $\nabla h(x_0) = 0$ e a restrição linearizada não tem solução.
- De $x_0 = (2;\ 0{,}5)$: **11 iterações** até $x^* = (-\sqrt2, -1/\sqrt2)$.
- Multiplicador $-1{,}41421356$: o sinal vem da convenção do SciPy, $\nabla f = \lambda\nabla h$.
- Com $B_0 = I$ os primeiros passos são longos; o BFGS acumula curvatura e os passos encurtam.

</div>
<div>

![h:400](figuras-apresentacao/03-slsqp-livro.png)

</div>
</div>

---

## Lagrangiano aumentado

A penalidade quadrática $f + \frac{\mu}{2}\sum h_j^2$ dá $h_j \approx \lambda_j^*/\mu$: só é viável com $\mu \to \infty$, e a hessiana fica mal condicionada.

Somando a penalidade ao **lagrangiano**:

$$\hat f(x;\lambda,\mu) = f(x) + \sum_j \lambda_j h_j(x) + \frac{\mu}{2}\sum_j h_j(x)^2, \qquad \lambda \leftarrow \lambda + \mu\, h(x)$$

agora $h_j \approx (\lambda_j^* - \lambda_j)/\mu$: a violação cai porque $\lambda$ melhora, sem $\mu \to \infty$.

1. $x_k^* = \arg\min_x \hat f(x;\lambda_k,\mu_k)$ por **L-BFGS-B** (trata $x_i \ge -1 + 10^{-8}$);
2. $\lambda_{k+1} = \lambda_k + \mu_k h(x_k^*)$, $\;\mu_{k+1} = \rho\,\mu_k$.

Na gota: $h(x) = \hat V(x)/\hat V_0 - 1$, $\mu_0 = 1000$, $\rho = 2$, parada em $\lvert h\rvert \le 10^{-10}$.

---

## Validação no Exemplo 5.8 do livro

$\mu_0 = 0{,}5$, $\rho = 1{,}1$, partindo de $x_0 = (0, 0)$; a solução exata tem $\lambda^* = \sqrt2$.

| $k$ | $\mu_k$ (livro) | $\lambda_k$ (livro) | $\mu_k$ (nosso) | $\lambda_k$ (nosso) |
|---|---|---|---|---|
| 0 | 0,50 | 0,000 | 0,5000 | 0,000000 |
| 2 | 0,61 | 1,146 | 0,6050 | 1,145865 |
| 9 | 1,18 | 1,413 | 1,1790 | 1,413111 |
| 19 (final) | | $\sqrt2 \approx 1{,}414214$ | | **1,414214** |

Coincide em todas as casas publicadas (Fig. 5.32). Erro final em $\lambda$: $4{,}1\times10^{-9}$.

---

## Comparação dos métodos ($N = 30$)

| $\hat V$ | Método | $\hat d$ | $\hat\lambda$ | Iterações | Tempo (s) |
|---|---|---|---|---|---|
| $\hat V^*/3$ | EDO (tiro) | 2,638192 | 0,367023 | | |
| | SLSQP | 2,644203 | 0,367151 | 52 | 0,01 |
| | Lagr. aumentado | 2,644203 | 0,367151 | 4 (265) | 0,08 |
| $2\hat V^*/3$ | EDO (tiro) | 3,808177 | 0,244863 | | |
| | SLSQP | 3,817056 | 0,245067 | 47 | 0,01 |
| | Lagr. aumentado | 3,817055 | 0,245067 | 5 (276) | 0,07 |
| $\hat V^*$ | EDO (tiro) | 5,371101 | 0,150701 | | |
| | SLSQP | 5,253596 | 0,155719 | 55 | 0,01 |
| | Lagr. aumentado | 5,253594 | 0,155719 | 5 (341) | 0,08 |

<div class="small">

Os dois otimizadores chegam à **mesma solução discreta** (altura a menos de $4\times10^{-7}$). A diferença para a EDO é a discretização: 0,23% em $\hat d$, e 2,2% em $\hat V^*$. Entre parênteses, as iterações do L-BFGS-B.

</div>

---

## Perfis: EDO contra otimização

![w:740](figuras-apresentacao/04-comparacao-perfis.png)

<div class="small">

Linha: EDO. Marcadores: SLSQP e lagrangiano aumentado com $N = 30$. Perto de $\hat V^*$ a gota está no limite da estabilidade e a energia quase não muda com a forma, por isso o erro de discretização cresce.

</div>

---

## Convergência e custo em $N$ ($\hat V = 2\hat V^*/3$)

![w:880](figuras-apresentacao/05-convergencia.png)

<div class="small">

Dobrar $N$ divide o erro em $\hat\lambda$ por cerca de 4 (ordem 2,0–2,2) e em $\hat d$ por 3,4–3,8: **segunda ordem**, como uma poligonal numa curva suave. Tempo: SLSQP de 0,01 s a 0,21 s (subproblema denso $O(N^3)$); lagrangiano aumentado de 0,03 s a 0,30 s, sempre com 4 ou 5 iterações externas.

</div>

---

## Iterações do lagrangiano aumentado ($\hat V^*/3$, $N = 30$)

![w:860](figuras-apresentacao/06-historico-al.png)

<div class="small">

1º subproblema ($\lambda_0 = 0$): $\lvert h\rvert = 4{,}34\times10^{-3}$, igual à previsão $\hat\lambda\hat V_0/\mu_0 = 4{,}33\times10^{-3}$. Cada atualização de $\lambda$ reduz a violação em 2 a 3 ordens; $\lvert h\rvert \le 10^{-10}$ na 4ª iteração, com $\mu = 8000$. O multiplicador para a $2\times10^{-8}$ do SLSQP e a $1{,}3\times10^{-4}$ da EDO (discretização).

</div>

---

## O multiplicador é a pressão no bico

![w:600](figuras-apresentacao/07-lambda-volume.png)

<div class="small">

18 volumes, lagrangiano aumentado com $N = 64$ contra $(A - B\hat d)/\pi$ da EDO: diferença menor que $8{,}1\times10^{-5}$ até $\hat V = 30$, e $2{,}4\times10^{-3}$ em $\hat V^*$. A pressão é máxima perto da semiesfera ($\hat V \approx 2$; sem gravidade, $2\pi/3 \approx 2{,}09$).

</div>

---

## Perto do volume máximo: a gota se desprende

<div class="cols">
<div>

Com $\mu_0 = 10$ em vez de 1000, o 1º subproblema ($\lambda = 0$) quase ignora a restrição e encolhe a gota.

- O método converge para **outra** solução: 24 dos 29 pontos colapsam em $x_i = -1$ e o perfil passa pelo eixo.
- Gota estrangulada, já desprendida, com energia **17% menor**: $\hat E = 32{,}30$ contra $39{,}12$.
- A gota pendente em $\hat V^*$ é só um **mínimo local**.

Remédio: $\mu_0$ grande, pois $\lvert h\rvert \approx \hat\lambda\hat V_0/\mu_0$ no 1º subproblema (abaixo de 1% com $\mu_0 = 1000$).

</div>
<div>

![h:460](figuras-apresentacao/08-descolamento.png)

</div>
</div>

---

## Gota tridimensional

- Malha de triângulos planos: calota com $n_a$ anéis $\times$ $n_s$ setores; cada vértice livre anda na espinha $P_i(x) = P_i^0 + x_i(P_i^0 - c)$.
- Bico **circular** (raio 1) ou **quadrado** $[-1, 1]^2$; o anel do corte é a borda do bico e fica fixo.
- Triângulo $a, b, c$, com $N = (b - a)\times(c - a)$: energia $\lvert N\rvert/2 + (B/4)N_z S$ e volume $a\cdot(b\times c)/6$. **Gradiente exato:**

$$\frac{\partial\lvert N\rvert}{\partial b} = v\times n,\quad \frac{\partial\lvert N\rvert}{\partial c} = n\times u,\quad \frac{\partial\hat V_\triangle}{\partial a} = \frac{b\times c}{6},\ \ldots$$

- **Parede** $\hat x \le w$: como cada vértice anda numa reta, a restrição é **linear** em $x_i$:

$$(e_x\cdot d_i)\,x_i \le w - e_x\cdot c - e_x\cdot d_i, \qquad d_i = P_i^0 - c$$

---

## Validação 3D: bico circular contra a EDO

![w:860](figuras-apresentacao/09-eixo3d.png)

<div class="small">

Os vértices caem sobre o perfil da EDO. Erro $\propto n^{-1}$, isto é, **2ª ordem** em $h \propto n^{-1/2}$: ordem observada de 1,92–1,95 em $\hat\lambda$ e 1,64–1,81 em $\hat d$. Na malha $24\times48$ (1105 variáveis), 0,3% em $\hat d$ e menos de 0,2% em $\hat\lambda$. Gradiente exato contra diferenças finitas ($8\times16$): 0,22 s contra 2,8 s.

</div>

---

## Sem simetria: bico quadrado e parede ($\hat V = 20$)

![w:840](figuras-apresentacao/10-gota3d.png)

| Bico | Variáveis | Iterações | Tempo (s) | $\hat d$ | $\hat E$ | $\hat\lambda$ |
|---|---|---|---|---|---|---|
| circular | 265 | 364 | 6,12 | 3,5066 | 28,8379 | 0,2764 |
| quadrado | 265 | 88 | 1,05 | 3,3216 | 28,6492 | 0,2789 |
| circular + parede | 265 | 119 | 1,43 | 3,5948 | 29,1348 | 0,2810 |

<div class="small">

No bico quadrado, o desvio do raio ao longo de um anel cai de 12% no bico para menos de 1% a uma profundidade de 0,9.

</div>

---

## A parede e as condições KKT

![w:560](figuras-apresentacao/11-parede.png)

| Caso | $\hat d$ | $\hat x_{max}$ | $\hat E$ | $\hat\lambda$ | Ativas | $\max_j\sigma_j$ | $\sum_j\sigma_j$ |
|---|---|---|---|---|---|---|---|
| sem parede | 3,5066 | 1,605 | 28,8379 | 0,2764 | | | |
| com parede | 3,5948 | 1,000 | 29,1348 | 0,2810 | 20 de 121 | 0,0903 | 1,1554 |

<div class="small">

Só os vértices que encostam têm $\sigma_j > 0$ ($\sigma_j \ge 0$, $\sigma_j g_j = 0$): $\sigma_j$ faz o papel da força da parede. Energia e pressão sobem, pois a gota livre deixa de ser viável.

</div>

---

## Conclusões

- A forma da gota pendente sai tanto da EDO de Young–Laplace quanto do **mínimo da energia com volume fixo**, e o multiplicador de Lagrange é a **pressão no bico**: $\hat\lambda = A - B\hat d$.
- SLSQP e lagrangiano aumentado chegam à mesma solução discreta; o erro para a EDO é de **2ª ordem** em $N$.
- Com o gradiente exato, o SLSQP foi mais rápido até $N = 128$; o lagrangiano aumentado usou só 4 ou 5 subproblemas, sem o mal condicionamento da penalidade.
- Cuidados com o lagrangiano aumentado: $\mu_0$ grande (senão, gota desprendida em $\hat V^*$) e critério de parada compatível com a precisão dos subproblemas.
- Em 3D: reproduz a gota axissimétrica e resolve casos sem simetria (bico quadrado, parede com KKT).
- Próximos passos: lagrangiano aumentado na malha 3D e vértices livres nas três direções.
