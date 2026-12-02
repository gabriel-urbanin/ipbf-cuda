# Guia de estudo: o ipBF do zero

Este guia explica, sem pressa, tudo o que você precisa saber para entender a versão serial do ipBF (a **v0**) e o gabarito exato que valida os resultados. Ele foi escrito para quem está no primeiro ano de computação: cada ideia vem com uma analogia do dia a dia, depois um exemplo com números pequenos que dá para conferir na mão, e por fim o nome da função que vai implementar aquilo.

> **Situação em 30/11/2026.** Todas as versões do plano (v0 a v5) estão implementadas, validadas e medidas. A v0 está implementada e validada: o resultado é idêntico ao gabarito em 100% das consultas, nas duas cargas de trabalho. Os arquivos e funções citados aqui existem em `src/`. Todos os números do guia foram calculados ou medidos de verdade: os exemplos de hash usam MurmurHash3 com seed 42 (o autoteste do programa confere vários deles), e os números da tabela de rotas vêm do RIB `rib.20261101.0000.bz2`.

Os termos técnicos ficam em inglês (*hash*, *next hop*, *prefix*, *false positive*), porque é assim que aparecem no código e nos outros documentos. A especificação formal continua em [ipBF.md](ipBF.md). Este guia é a versão "conversada" dela.

**Como ler:** as seções 1 a 4 são a base. As seções 5 a 8 são o algoritmo. As seções 9 a 11 falam de validação, medição e do código. A seção 12 explica a versão em GPU, a seção 13 mostra o que as medições dela ensinam, a seção 14 conta o que aconteceu com cada otimização, e a seção 15 mostra o que acontece sem os filtros. No fim há um glossário e perguntas de revisão com resposta. Leitura completa: cerca de uma hora.

---

## 0. O filme inteiro em um minuto

```text
        CONSTRUÇÃO (uma vez)                         CONSULTA (milhões de vezes)

prefixes.txt ──► expansão ──► entradas                     IP de destino
1,16 milhão      (seção 6)    4,65 milhões                      │
de prefixos                       │                             ▼
                      ┌───────────┴──────────┐      até 4 rodadas: /32, /24, /16, /8
                      ▼                      ▼                  │
               8 filtros 3D             tabela hash             ▼
               (seções 3 a 5)           (seção 7)     os 8 filtros dizem "talvez"?
                                                        │ não            │ sim
                                                        ▼                ▼
                                                 próxima rodada   a tabela confirma?
                                                                    │ não       │ sim
                                                                    ▼           ▼
                                                             próxima rodada   next hop
```

Em uma frase: os **filtros** são um jeito barato de dizer "com certeza não está aqui", e a **tabela hash** é o lugar caro onde mora a resposta de verdade. O filtro existe para evitar visitas inúteis à tabela.

---

## 1. O problema: para onde eu mando este pacote?

### 1.1 O que um roteador faz

Um roteador é como um funcionário dos Correios numa central de triagem. Chega um pacote com um endereço de destino. O funcionário não sabe o caminho completo até a casa da pessoa: ele só precisa decidir **em qual esteira** colocar o pacote. A próxima central decide o passo seguinte.

Na internet, a "esteira" se chama ***next hop*** (próximo salto) e a decisão se chama ***IP lookup***. Um roteador de núcleo faz isso milhões de vezes por segundo, e é por isso que vale a pena usar uma GPU.

### 1.2 O que é um endereço IPv4

Um endereço IPv4 são **32 bits**. Para facilitar a leitura, escrevemos esses 32 bits como quatro números de 0 a 255, um para cada grupo de 8 bits. Cada grupo é um **octeto**.

```text
   10   .    1    .    6    .   77
00001010  00000001  00000110  01001101
   o1        o2        o3        o4
```

Para o computador, isso é um único número inteiro de 32 bits (`uint32_t`):

```text
10·2^24 + 1·2^16 + 6·2^8 + 77 = 167839309 = 0x0A01064D
```

Neste projeto o primeiro octeto fica sempre nos bits mais altos. Para pegar um octeto, deslocamos e mascaramos:

```c
o1 = (ip >> 24) & 0xFF;   o2 = (ip >> 16) & 0xFF;
o3 = (ip >>  8) & 0xFF;   o4 =  ip        & 0xFF;
```

### 1.3 O que é um prefixo

A tabela de rotas não guarda um destino para cada endereço (seriam 4 bilhões de linhas). Ela guarda **blocos** de endereços. É como um CEP: os primeiros dígitos dizem a região, e todos os endereços daquela região vão para a mesma esteira.

Um bloco é escrito como `endereço/comprimento`, por exemplo `10.1.0.0/16`. O número depois da barra diz **quantos bits do começo são fixos**. Essa parte fixa é o **prefixo**.

| Prefixo | Bits fixos | Endereços cobertos | Quantos |
|---|---|---|---|
| `10.0.0.0/8` | os 8 primeiros (`10`) | 10.0.0.0 a 10.255.255.255 | 16.777.216 |
| `10.1.0.0/16` | os 16 primeiros (`10.1`) | 10.1.0.0 a 10.1.255.255 | 65.536 |
| `10.1.4.0/22` | os 22 primeiros | 10.1.4.0 a 10.1.7.255 | 1.024 |
| `10.1.6.0/23` | os 23 primeiros | 10.1.6.0 a 10.1.7.255 | 512 |

Quanto **maior** o número depois da barra, **menor** e mais específico é o bloco.

Para saber se um IP pertence a um prefixo `/L`, zeramos os bits que não são fixos e comparamos. Zerar esses bits se chama **aplicar a máscara**:

```c
mascara = 0xFFFFFFFF << (32 - L);       // L = 24  ->  0xFFFFFF00
(ip & mascara) == endereco_do_prefixo   // 10.1.6.77 & mascara(24) = 10.1.6.0
```

### 1.4 Longest prefix match (LPM)

Repare que os quatro blocos da tabela acima ficam **um dentro do outro**. O endereço `10.1.6.77` pertence aos quatro ao mesmo tempo. Qual deles vale?

A regra da internet é: **vence o prefixo mais longo**, ou seja, o mais específico. É o mesmo raciocínio de uma placa de trânsito: "Minas Gerais, siga em frente" e "Belo Horizonte, saída à direita". Se você vai para Belo Horizonte, obedece à placa mais específica.

Esta é a **tabela de brinquedo** que vamos usar no guia inteiro:

| Prefixo | Next hop |
|---|---|
| `10.0.0.0/8` | 100 |
| `10.1.0.0/16` | 200 |
| `10.1.4.0/22` | 300 |
| `10.1.6.0/23` | 400 |

E estas são as respostas corretas para alguns destinos:

| IP de destino | Prefixos que cobrem o IP | Mais longo | Resposta |
|---|---|---|---|
| `10.1.6.77` | /8, /16, /22, /23 | /23 | **400** |
| `10.1.5.0` | /8, /16, /22 | /22 | **300** |
| `10.1.9.9` | /8, /16 | /16 | **200** |
| `10.200.1.1` | /8 | /8 | **100** |
| `11.2.3.4` | nenhum | | **sem rota** |

Quando nenhum prefixo cobre o IP, a resposta é o valor especial `NO_ROUTE = 0xFFFFFFFF`.

**O projeto inteiro é isto:** dada uma tabela com cerca de 1,16 milhão de prefixos reais e 10 milhões de IPs de destino, devolver o next hop certo para cada IP, o mais rápido possível.

No nosso caso o "next hop" é o **ASN de origem** do prefixo (o número da organização dona do bloco). É um substituto: o arquivo do RouteViews não diz por qual porta um roteador de verdade mandaria o pacote.

---

## 2. Hash: o liquidificador de números

Uma **função de hash** recebe um dado qualquer (aqui, alguns bytes) e devolve um número de tamanho fixo (aqui, 32 bits, de 0 a 4.294.967.295). Pense num liquidificador: você coloca os ingredientes e sai uma mistura que não lembra em nada o que entrou.

Três propriedades importam para nós:

1. **Determinística.** A mesma entrada dá sempre a mesma saída. Sem isso não daria para procurar depois o que foi guardado.
2. **Espalha bem.** As saídas ficam distribuídas por toda a faixa de 32 bits, sem amontoar.
3. **Efeito avalanche.** Mudar um único bit da entrada muda a saída completamente.

Usamos a **MurmurHash3** (versão `x86_32`), uma função rápida e muito usada, que não é criptográfica. Ela recebe também uma **seed** (semente): um número que muda o "tempero" da mistura. Com a mesma entrada e outra seed, a saída é totalmente diferente.

Exemplo real, com os bytes `10 1 5 0 24`:

| Bytes de entrada | Seed | Hash |
|---|---|---|
| `10 1 5 0 24` | 42 | 1.669.941.110 |
| `10 1 5 0 24` | 42 | 1.669.941.110 (igual: determinística) |
| `10 1 5 `**`1`**` 24` | 42 | 3.825.896.580 (um byte mudou, tudo mudou) |
| `10 1 5 0 24` | **43** | 3.987.518.062 (outra seed, outro resultado) |

**Para que serve?** Para transformar uma chave em uma **posição**. Se eu tenho um vetor com `m` posições, a posição da chave é `hash % m` (o resto da divisão). Como o hash espalha bem, as chaves ficam distribuídas pelo vetor. Vamos usar isso duas vezes: para escolher um bit no filtro e para escolher uma gaveta na tabela.

Função: `murmur3_32(bytes, quantos_bytes, seed)` em `src/murmur3.cuh`.

---

## 3. Bloom filter: o porteiro com lâmpadas

### 3.1 A ideia

Imagine o porteiro de uma festa com um milhão de convidados. A lista completa não cabe na mesa dele. Em vez da lista, ele tem uma fileira de **lâmpadas**, todas apagadas no começo.

- **Para cadastrar um convidado:** ele passa o nome pelo liquidificador (hash), obtém um número e **acende a lâmpada** daquele número.
- **Quando alguém chega:** ele calcula o número do nome e olha a lâmpada.
  - **Apagada:** essa pessoa *com certeza* não foi cadastrada. Se tivesse sido, a lâmpada estaria acesa.
  - **Acesa:** *talvez* seja convidada. A lâmpada pode ter sido acesa por ela ou por outra pessoa que caiu no mesmo número.

Esse é o **Bloom filter** (Burton Bloom, 1970): um vetor de bits que responde "está no conjunto?" com duas respostas possíveis, **"não, com certeza"** ou **"talvez"**.

### 3.2 Exemplo com 16 lâmpadas

Vamos cadastrar três endereços num filtro de 16 bits. A chave são os 4 octetos, a seed é 42, e a posição é `hash % 16`.

| Inserir | Hash | `hash % 16` |
|---|---|---|
| `10.1.4.0` | 3.073.728.043 | 11 |
| `10.1.5.0` | 2.642.475.983 | 15 |
| `10.1.6.0` | 711.034.710 | 6 |

```text
posição:  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
bit:      0  0  0  0  0  0  1  0  0  0  0  1  0  0  0  1
```

Agora as consultas:

| Consultar | Hash | `hash % 16` | Bit | Resposta do filtro | Verdade |
|---|---|---|---|---|---|
| `10.1.5.0` | 2.642.475.983 | 15 | 1 | talvez | está |
| `10.1.8.0` | 3.508.896.277 | 5 | 0 | **não** | não está |
| `10.1.7.0` | 1.144.983.446 | 6 | 1 | talvez | **não está!** |

A última linha é um **falso positivo** (*false positive*, FP): `10.1.7.0` nunca foi inserido, mas caiu na lâmpada 6, que o `10.1.6.0` tinha acendido.

### 3.3 As duas regras de ouro

1. **Nunca há falso negativo.** Se um item foi inserido, o bit dele está aceso e ninguém apaga bits. O filtro nunca diz "não" para algo que está lá.
2. **Pode haver falso positivo.** Por isso um "talvez" precisa ser **confirmado** em outro lugar. No nosso caso, na tabela hash.

Consequência: um falso positivo **nunca muda a resposta final**. Ele só custa tempo, porque provoca uma visita inútil à tabela.

### 3.4 Quanto custa errar pouco

Quanto mais lâmpadas por convidado, menor a chance de duas pessoas caírem na mesma. Esse número se chama **bits por item**, e no projeto é o parâmetro `c`.

Se há `n` itens e `m` bits, a fração de bits acesos é aproximadamente `1 − e^(−n/m)`. Como `c = m/n`, isso é `1 − e^(−1/c)`. E a chance de um item que **não** está no conjunto cair num bit aceso é exatamente essa fração.

| `c` (bits por item) | Bits acesos = chance de falso positivo |
|---|---|
| 1 | 63,2% |
| 2 | 39,3% |
| 4 | 22,1% |
| 8 | 11,8% |
| 16 | 6,1% |
| 32 | 3,1% |

O padrão do projeto será `c = 16`. Esse valor é um **parâmetro de experimento**: vamos variá-lo para ver a troca entre memória, velocidade e precisão.

> **Detalhe:** um Bloom filter clássico acende `k` lâmpadas por item, usando `k` hashes diferentes. O ipBF usa `k = 1` em cada filtro e compensa usando **oito filtros** (seção 5).

---

## 4. Bloom filter 3D: o prédio de salas

### 4.1 A ideia

O artigo do ipBF organiza os bits de um jeito diferente. Em vez de uma fileira de lâmpadas, imagine um **prédio**:

- `x` andares,
- `y` corredores em cada andar,
- `z` salas em cada corredor,
- e dentro de cada sala, um painel com **64 interruptores** (uma palavra de 64 bits, `uint64_t`).

Um único hash `h` decide tudo, com quatro restos de divisão:

```text
i = h % x      andar
j = h % y      corredor
k = h % z      sala
ρ = h % 64     interruptor dentro da sala

inserir:  B[i][j][k] |= (1 << ρ)        liga o interruptor
testar:   (B[i][j][k] >> ρ) & 1         olha se está ligado
```

(`ρ` é a letra grega "rô", só um nome para a posição do bit.) No total o prédio tem `x · y · z · 64` bits.

> **Errata E1.** A fórmula de teste impressa no artigo está invertida: ela dá "sim" quando o bit está apagado. Usamos o teste convencional acima.

### 4.2 Exemplo na mão

Um prédio pequeno com `x = 3`, `y = 5`, `z = 7`: são 105 salas e 105 × 64 = 6.720 bits. Vamos inserir a chave `10 1 5 0 24`, cujo hash com seed 42 é `h = 1.669.941.110`.

```text
h = 1669941110
 ├─ h % 3  = 2    andar        i
 ├─ h % 5  = 0    corredor     j
 ├─ h % 7  = 5    sala         k
 └─ h % 64 = 54   interruptor  ρ
```

Então ligamos o interruptor 54 da sala `B[2][0][5]`.

### 4.3 Como isso fica na memória

A memória do computador é uma fila única, não um prédio. As salas são numeradas em sequência, andar por andar, corredor por corredor:

```text
número da sala = (i · y + j) · z + k = (2 · 5 + 0) · 7 + 5 = 75      (de 0 a 104)
```

No código, o filtro é um vetor comum de `uint64_t` e a sala é `palavras[75]`. O "3D" existe só na conta do índice.

Funções: `bf3d_word_index`, `bf3d_set` e `bf3d_test` em `src/ipbf.cuh`.

### 4.4 Por que x, y e z são primos, e primos diferentes

O artigo pede que as três dimensões sejam números primos. O motivo fica claro com um contraexemplo.

**Se duas dimensões fossem iguais**, por exemplo `x = y = 5`, então `i = h % 5` e `j = h % 5` seriam **sempre o mesmo número**. Só seriam usadas as salas com andar igual a corredor: 5 × 7 = 35 das 175 salas. Os outros 80% do prédio ficariam vazios para sempre, e o filtro teria muito mais falsos positivos do que o tamanho dele sugere.

Com três primos **diferentes**, os três restos não têm relação entre si, e todas as salas são alcançáveis. Esse fato tem nome: Teorema Chinês do Resto.

**E precisam ser ímpares**, ou seja, o 2 fica de fora. O interruptor `ρ = h % 64` já usa os 6 bits mais baixos de `h`. Com `x = 2`, o andar seria o último bit de `h`, que também é o último bit de `ρ`: andar par só com interruptor par, e metade dos bits nunca seria usada.

Regra do projeto: para cada filtro, calculamos quantas palavras são necessárias (`c` × número de chaves ÷ 64) e escolhemos **três primos ímpares consecutivos e diferentes** cujo produto alcance esse valor. O menor prédio possível é 3 × 5 × 7. Função: `choose_primes` em `src/ipbf_build.cuh`.

> **Para pensar: o prédio é uma fileira disfarçada.**
> Com primos ímpares e diferentes, cada combinação (andar, corredor, sala, interruptor) corresponde a exatamente um valor de `h % (64·x·y·z)`. No exemplo, a um valor de `h % 6720`. Ou seja: o filtro 3D se comporta como um Bloom filter comum de 6.720 bits em que a posição é `h % 6720`, só que com os bits guardados em outra ordem.
> Isso significa que o formato do prédio (alto e fino, ou baixo e largo) **não muda** a taxa de falsos positivos. Só o tamanho total importa. É uma observação que o artigo não faz e que vamos conferir nos experimentos E3 e E7.

---

## 5. ipBF: oito filtros em vez de um

### 5.1 A ideia do artigo

O ipBF (Patgiri, Borgohain e Nayak, 2018) guarda cada endereço em **oito** filtros 3D. Quatro olham o endereço na ordem normal (*forward*, F1 a F4) e quatro na ordem invertida (*reverse*, R1 a R4). A cada nível, a chave perde o primeiro octeto.

Para o endereço `o1.o2.o3.o4`:

| Nível | Filtro forward | Chave | Filtro reverse | Chave |
|---|---|---|---|---|
| 1 | F1 | `o1 o2 o3 o4` | R1 | `o4 o3 o2 o1` |
| 2 | F2 | `o2 o3 o4` | R2 | `o3 o2 o1` |
| 3 | F3 | `o3 o4` | R3 | `o2 o1` |
| 4 | F4 | `o4` | R4 | `o1` |

**Inserir** um endereço liga um bit em cada um dos 8 filtros.

**Consultar** um endereço percorre duas "correntes":

```text
flagF = F1 e F2 e F3 e F4      (corrente forward: para no primeiro "não")
flagR = R1 e R2 e R3 e R4      (corrente reverse: só roda se a forward passou)
presente = flagF e flagR
```

A analogia é um prédio com **oito portarias em sequência**. Para entrar, você precisa do "talvez" de todas. Um impostor (falso positivo) teria de dar sorte oito vezes. E basta **um** "não" para ser barrado, sem passar pelas portarias seguintes. Essa parada antecipada (*early exit*) é o que torna rápidas as consultas de endereços que não estão na tabela.

Só quando `presente` é verdadeiro o algoritmo vai à tabela hash buscar o next hop.

### 5.2 O que o artigo promete, e o que vamos medir

O artigo diz que, com oito filtros, um falso positivo é "impraticável". Há dois motivos para desconfiar, e por isso o projeto **mede** a taxa em vez de acreditar (errata E4):

1. **As oito portarias não são independentes.** As oito chaves vêm do mesmo endereço. Não são oito sorteios separados.
2. **Os filtros dos níveis 3 e 4 quase não filtram.** F4 olha só o último octeto. Existem apenas 256 valores possíveis, e uma tabela com um milhão de rotas contém praticamente todos. Uma portaria que diz "talvez" para todo mundo não barra ninguém.

Guarde essa segunda ideia. Ela volta com mais força na seção 6.4, e os números medidos estão na seção 10.

---

## 6. De "endereço exato" para LPM: expansão de prefixos

### 6.1 O buraco do artigo

Releia a seção 5: o ipBF responde "este **endereço exato** foi inserido?". Mas a tabela de rotas tem **prefixos**, não endereços, e a pergunta real é "qual o prefixo mais longo que cobre este endereço?". O artigo não diz como fazer isso.

O projeto fechou essa questão na decisão **D1(b)** de [ipBF.md](ipBF.md): **expansão de prefixos para fronteiras de octeto**.

### 6.2 A ideia: arredondar o comprimento para cima

O ipBF pensa em octetos. Então deixamos na estrutura somente prefixos com comprimento **8, 16, 24 ou 32**. Todo prefixo `/L` é trocado por vários prefixos menores, do próximo comprimento permitido, que juntos cobrem exatamente os mesmos endereços.

`10.1.4.0/22` cobre de 10.1.4.0 a 10.1.7.255. O próximo comprimento permitido é 24. Um /24 cobre 256 endereços, então precisamos de `2^(24−22) = 4` deles:

```text
10.1.4.0/22   ──►   10.1.4.0/24     todos com o next hop
                    10.1.5.0/24     do /22 original (300)
                    10.1.6.0/24
                    10.1.7.0/24
```

É como trocar uma nota de 100 por quatro de 25: o valor total é o mesmo, só mudou o formato.

Cada resultado vira uma **entrada**: o par **(endereço com os octetos restantes zerados, comprimento)**. Esse par é a chave tanto dos filtros quanto da tabela hash.

Regra geral: um `/L` vira `2^(B−L)` entradas, onde `B` é o próximo valor em {8, 16, 24, 32} maior ou igual a `L`. Um /24 fica como está (1 entrada). Um /17 vira 128 entradas /24. Um /25 vira 128 entradas /32.

### 6.3 A regra de colisão: quem veio do prefixo mais longo vence

Na tabela de brinquedo existem `10.1.4.0/22 → 300` e `10.1.6.0/23 → 400`. Expandindo os dois:

```text
10.1.4.0/22 → 300  gera:  10.1.4.0/24   10.1.5.0/24   10.1.6.0/24   10.1.7.0/24
10.1.6.0/23 → 400  gera:                              10.1.6.0/24   10.1.7.0/24
                                                      └───── colisão ─────┘
```

Duas entradas nasceram duas vezes, com next hops diferentes. Qual fica? **A que veio do prefixo original mais longo**, aqui o /23, com next hop 400.

Para ver por quê, pegue o IP `10.1.6.77`. Pela seção 1.4 a resposta correta é 400, porque o /23 é mais específico que o /22. Se a entrada `(10.1.6.0, 24)` ficasse com 300, o programa responderia errado. É o erro mais fácil de cometer nesta implementação, e o gabarito da seção 9 existe em parte para pegá-lo.

A tabela de brinquedo expandida fica com 6 entradas:

| Entrada (endereço, comprimento) | Veio de | Next hop |
|---|---|---|
| (10.0.0.0, 8) | /8 | 100 |
| (10.1.0.0, 16) | /16 | 200 |
| (10.1.4.0, 24) | /22 | 300 |
| (10.1.5.0, 24) | /22 | 300 |
| (10.1.6.0, 24) | /23 (venceu o /22) | 400 |
| (10.1.7.0, 24) | /23 (venceu o /22) | 400 |

Função: `expand_prefixes` em `src/ipbf_build.cuh`.

### 6.4 O comprimento entra na chave

Há uma armadilha. Suponha que só exista o prefixo `10.0.0.0/24`. Se a chave fosse apenas o endereço, a entrada seria `10.0.0.0`. Agora consulte `10.0.1.5`: na tentativa /16 a chave também seria `10.0.0.0`, e o programa acharia uma rota que não existe.

Por isso a chave é o par **(endereço, comprimento)**, e o comprimento entra no hash como um byte a mais no fim. As chaves dos oito filtros ficam assim (`L` é 8, 16, 24 ou 32):

| Nível | Forward | Reverse |
|---|---|---|
| 1 | `o1 o2 o3 o4 L` | `o4 o3 o2 o1 L` |
| 2 | `o2 o3 o4 L` | `o3 o2 o1 L` |
| 3 | `o3 o4 L` | `o2 o1 L` |
| 4 | `o4 L` | `o1 L` |

Como os octetos depois do prefixo estão zerados, várias chaves forward viram **constantes**. Numa entrada /24, `o4` é sempre 0, então a chave de F4 é sempre `0 24`, igual para todas as entradas /24.

| Rodada | Filtros com chave constante | Filtros que carregam a entrada inteira |
|---|---|---|
| /32 | nenhum | F1, R1 |
| /24 | F4 | F1, R1, R2 |
| /16 | F3, F4 | F1, R1, R2, R3 |
| /8 | F2, F3, F4 | F1, R1, R2, R3, R4 |

Um filtro com chave constante responde "talvez" sempre. Na v0 testamos todos mesmo assim, para sermos fiéis ao artigo. Pular esses testes é uma otimização possível depois, e teria de ser documentada como desvio.

### 6.5 A consulta: quatro rodadas

Com tudo em fronteiras de octeto, procurar o prefixo mais longo vira procurar **do mais específico para o mais geral**:

```text
para L em 32, 24, 16, 8:
    chave = (ip com os bits depois de L zerados, L)
    se os 8 filtros dizem "talvez" para a chave:
        se a tabela hash tem a chave:
            devolve o next hop          ← primeira confirmação = resposta
devolve NO_ROUTE
```

**Por que a primeira confirmação é a resposta certa?** Seja `P` o prefixo original mais longo que cobre o IP, e `B` o comprimento para o qual ele foi expandido.

- Nas rodadas **mais longas** que `B` nada é confirmado. Uma entrada ali teria vindo de um prefixo original mais longo que `P` cobrindo o IP, e esse prefixo não existe.
- Na rodada `B` a entrada existe (foi gerada por `P`), e pela regra de colisão guarda o next hop do prefixo mais longo que a gerou, que é o próprio `P`.

Função: `ipbf_lookup` em `src/ipbf.cuh`.

### 6.6 O preço: a tabela cresce

A expansão multiplica o número de entradas. Estes são os números reais do RIB do projeto:

| Comprimento original | Prefixos | Vira | Entradas únicas |
|---|---|---|---|
| /8 | 16 | /8 | 16 |
| /9 a /16 | 18.450 | /16 | 33.937 |
| /17 a /24 | 1.140.117 | /24 | 4.498.066 |
| /25 a /32 | 2.212 | /32 | 113.532 |
| **Total** | **1.160.795** | | **4.645.551** |

São **4,0 vezes** mais entradas do que prefixos. Antes de resolver as colisões seriam 5.688.683. Quase tudo vira /24, porque 64% dos prefixos já são /24 (746.187) e os /17 a /23 também caem ali. Não há rota padrão (`/0`) nem prefixos mais curtos que /8 neste RIB.

Por isso os filtros e a tabela são dimensionados pelo número de **entradas**, e nunca pelo número de linhas do `prefixes.txt`.

---

## 7. A tabela hash: os escaninhos

### 7.1 Por que o filtro sozinho não basta

1. O filtro só guarda bits. Ele **não tem onde guardar o next hop**.
2. O filtro pode dar falso positivo. Alguém precisa dar a palavra final.

A tabela hash faz as duas coisas: guarda `(endereço, comprimento) → next hop` e responde com exatidão se a chave existe.

E por que não usar só a tabela? Porque ela é grande (mais de 100 MB aqui), e cada consulta é um acesso aleatório caro à memória. Com até quatro rodadas por IP, a maior parte das tentativas não encontra nada. O filtro, bem menor, elimina a maioria dessas tentativas antes de elas chegarem à tabela.

### 7.2 Como funciona: escaninhos com vizinho

Imagine uma parede de **escaninhos numerados**. Para guardar uma chave:

1. Calcule `hash(chave) % número_de_escaninhos`. Esse é o escaninho "de casa".
2. Se estiver vazio, guarde ali.
3. Se estiver ocupado por outra chave (**colisão**), tente o próximo. E o próximo. Depois do último, volte para o primeiro.

Para procurar, faça o mesmo caminho: comece no escaninho de casa e ande até **achar a chave** (encontrou) ou até achar um **escaninho vazio** (não existe, porque se existisse teria sido guardada antes desse vazio).

Isso se chama ***open addressing* com *linear probing*** (decisão D4). Cada escaninho visitado é uma ***probe***.

Cada escaninho (*slot*) tem 12 bytes, três números de 32 bits (decisão D7):

```text
┌──────────────┬──────────────┬──────────────┐
│ endereço     │ comprimento  │ next hop     │
│ uint32       │ uint32       │ uint32       │
└──────────────┴──────────────┴──────────────┘
  comprimento == 0 significa "escaninho vazio" (nenhuma entrada real tem comprimento 0)
```

### 7.3 Exemplo com a tabela de brinquedo

São 6 entradas. Com ***load factor*** (fator de carga) 0,5, a tabela tem `6 / 0,5 = 12` escaninhos. O hash é o mesmo MurmurHash3 sobre os 5 bytes `o1 o2 o3 o4 L`, mas com **outra seed** (aqui 1042), para que a posição na tabela não seja amarrada à posição nos filtros.

| Inserir | `hash % 12` (casa) | Caminho | Fica em |
|---|---|---|---|
| (10.0.0.0, 8) | 8 | 8 | 8 |
| (10.1.0.0, 16) | 3 | 3 | 3 |
| (10.1.4.0, 24) | 3 | 3 ocupado → 4 | 4 |
| (10.1.5.0, 24) | 8 | 8 ocupado → 9 | 9 |
| (10.1.6.0, 24) | 9 | 9 ocupado → 10 | 10 |
| (10.1.7.0, 24) | 0 | 0 | 0 |

```text
slot:   0           1  2  3            4            5  6  7  8           9            10           11
        10.1.7.0/24 ·  ·  10.1.0.0/16  10.1.4.0/24  ·  ·  ·  10.0.0.0/8  10.1.5.0/24  10.1.6.0/24  ·
        →400              →200         →300                  →100        →300         →400
```

Procurar `(10.1.6.0, 24)`: a casa é 9. O slot 9 tem `(10.1.5.0, 24)`, que não é a chave. O slot 10 tem a chave: **encontrou, next hop 400**, em 2 probes.

Procurar uma chave que não existe e cuja casa seja 1: o slot 1 está vazio, então **não existe**, em 1 probe.

Função: `table_find` em `src/ipbf.cuh`.

### 7.4 Load factor: espaço contra tempo

O load factor é a fração de escaninhos ocupados. Quanto mais cheia a parede, mais longas as filas de vizinhos. Para linear probing, o número médio de probes é aproximadamente:

| Load factor | Probes quando a chave existe | Probes quando não existe |
|---|---|---|
| 0,5 | 1,5 | 2,5 |
| 0,9 | 5,5 | 50,5 |

O padrão do projeto é 0,5, e o valor é um parâmetro de experimento. O número de escaninhos é exatamente `entradas / load factor` (decisão D8), para que 0,5 signifique de fato 0,5.

No dado real: 4.645.551 entradas ÷ 0,5 = 9.291.102 escaninhos × 12 bytes ≈ **111,5 MB**.

> **Regra do projeto:** a versão serial e a versão CUDA usam **a mesma** tabela, com o mesmo layout e a mesma função de busca. Se a CPU usasse um `std::unordered_map` pronto e a GPU uma tabela feita à mão, a comparação de desempenho não seria justa.

---

## 8. Uma consulta do começo ao fim

Vamos seguir `10.1.6.77` pela estrutura de brinquedo: 6 entradas, oito filtros de 3 × 5 × 7, tabela de 12 escaninhos. Todos os números abaixo foram calculados de verdade.

### Rodada /32

Chave: `(10.1.6.77, 32)`. Nada é zerado.

- **F1** faz o hash de `10 1 6 77 32`, calcula (andar, corredor, sala, interruptor) e encontra o bit **apagado**. Resposta: **não**.
- A corrente forward para aqui. F2, F3, F4 e toda a corrente reverse **nem são consultados**.

Custo: 1 leitura de memória. A tabela não foi tocada.

### Rodada /24

Chave: `(10.1.6.0, 24)`. O último octeto foi zerado.

| Filtro | Bytes da chave | Hash (seed 42) | andar, corredor, sala | interruptor | Bit |
|---|---|---|---|---|---|
| F1 | `10 1 6 0 24` | 1.330.374.382 | 1, 2, 1 | 46 | 1 |
| F2 | `1 6 0 24` | 2.363.325.908 | 2, 3, 6 | 20 | 1 |
| F3 | `6 0 24` | 3.389.240.309 | 2, 4, 0 | 53 | 1 |
| F4 | `0 24` | 2.152.752.288 | 0, 3, 1 | 32 | 1 |
| R1 | `0 6 1 10 24` | 221.864.281 | 1, 1, 2 | 25 | 1 |
| R2 | `6 1 10 24` | 3.122.879.353 | 1, 3, 6 | 57 | 1 |
| R3 | `1 10 24` | 3.441.249.946 | 1, 1, 1 | 26 | 1 |
| R4 | `10 24` | 3.260.535.024 | 0, 4, 5 | 48 | 1 |

Os oito disseram "talvez", então vamos à tabela. O hash da chave com a seed da tabela dá casa 9. O slot 9 tem outra chave, o slot 10 tem a nossa: **next hop 400**.

Custo da consulta inteira: 9 leituras de filtro e 2 de tabela. Resultado igual ao da seção 1.4.

### Outros dois casos, resumidos

**`10.1.9.9`** (resposta esperada: 200)

| Rodada | Chave | O que acontece |
|---|---|---|
| /32 | (10.1.9.9, 32) | F1 diz não |
| /24 | (10.1.9.0, 24) | F1 diz não |
| /16 | (10.1.0.0, 16) | os 8 dizem talvez, a tabela confirma no slot 3: **200** |

Uma curiosidade da rodada /24: se não parássemos em F1, veríamos F4, R3 e R4 dizendo "talvez". F4 testa a chave constante `0 24`. R3 testa `1 10 24` e R4 testa `10 24`, que são idênticas às das entradas `10.1.x.0/24` que existem. Esses filtros, sozinhos, não distinguem `10.1.9.0` de `10.1.6.0`. Quem barra é o F1.

**`11.2.3.4`** (resposta esperada: sem rota)

F1 diz "não" nas quatro rodadas. São 4 leituras de filtro, nenhuma visita à tabela, e o resultado é `NO_ROUTE`. É neste caminho que o filtro mais economiza trabalho.

---

## 9. O gabarito: como sabemos que está certo?

### 9.1 A ideia

O ipBF tem muitas partes onde dá para errar: a ordem dos octetos, a expansão, a regra de colisão, a tabela. Para confiar no resultado, comparamos com uma **segunda implementação**, escrita de outro jeito, que resolve o mesmo problema: o ***ground truth***, ou gabarito (decisão D5).

A regra é dura: o resultado do ipBF tem de ser **idêntico ao gabarito em 100% das consultas**. Não vale 99,99%.

### 9.2 A trie binária

O gabarito usa uma **trie binária**: uma árvore em que cada nível corresponde a um bit do endereço. Bit 0, desce para a esquerda. Bit 1, desce para a direita. Cada prefixo é um caminho a partir da raiz, e o nó onde o caminho termina guarda o next hop.

Exemplo com endereços de 4 bits (nos reais são 32) e os prefixos `1* → A`, `10* → B`, `101* → C`, `01* → D`:

```text
                 (raiz)
               0 /    \ 1
              ( )      (A)
                \ 1   0 /
                (D)   (B)
                        \ 1
                        (C)
```

Para consultar, descemos seguindo os bits do endereço e **lembramos o último next hop que vimos**:

| Endereço | Caminho | Resposta |
|---|---|---|
| `1011` | 1 (vê A) → 0 (vê B) → 1 (vê C) → 1: não há filho | **C** |
| `1100` | 1 (vê A) → 1: não há filho | **A** |
| `0110` | 0 (nó sem next hop) → 1 (vê D) → 1: não há filho | **D** |
| `0011` | 0 (nó sem next hop) → 0: não há filho | **sem rota** |

O último next hop visto é, por construção, o do prefixo mais longo.

### 9.3 Por que ele precisa ser independente

O gabarito só vale alguma coisa se **não compartilhar os erros** do que ele está conferindo. Por isso:

- ele é construído com os prefixos **originais**, sem expansão. Um erro na expansão ou na regra de colisão aparece como divergência;
- ele não usa hash, nem filtros, nem a tabela. O arquivo dele (`src/lpm_ref.cuh`) não inclui nada do ipBF.

E quem confere o gabarito? Uma terceira implementação, a mais simples possível: **força bruta**. Para cada IP, percorre todos os prefixos e guarda o mais longo que cobre o IP. É lenta demais para 10 milhões de consultas, mas serve para conferir a trie numa amostra.

### 9.4 O que "100% idêntico" prova, e o que não prova

Prova que, **para aquela tabela e aquelas consultas**, o ipBF devolve a resposta correta. Não prova nada sobre consultas que não foram feitas. Por isso a validação combina três coisas:

- **Duas cargas de trabalho** (*workloads*). A `synthetic` sorteia IPs dentro dos prefixos, então sempre há rota. A `random` sorteia IPs quaisquer, e 26,85% deles caem em "sem rota".
- **Um autoteste** com casos escolhidos a dedo que os sorteios dificilmente pegam: o primeiro e o último endereço de um bloco, um prefixo dentro de outro, um /32, a armadilha da seção 6.4.
- **Uma rodada com IDs únicos.** Prefixos aninhados costumam ter o mesmo ASN de origem. Nesse caso, casar com o prefixo errado daria o next hop certo por coincidência e o erro passaria. Trocando cada next hop pelo número da linha do prefixo, "idêntico" passa a significar "casou com o prefixo certo".

---

## 10. Como ler a saída do programa

O programa imprime os itens abaixo. Os valores são os da execução real com os parâmetros padrão (`c = 16`, load factor 0,5).

| O que aparece | O que significa | Valor medido |
|---|---|---|
| Prefixos carregados | linhas válidas do `prefixes.txt` | 1.160.795 |
| Entradas após a expansão | quantos pares (endereço, comprimento) existem | 4.645.551 |
| Por filtro: chaves distintas | quantas chaves diferentes aquele filtro recebeu | de 259 (F4) a 4.645.551 (F1 e R1) |
| Por filtro: x, y, z e bytes | o tamanho do "prédio" | F1: 103 × 107 × 109, 9,6 MB |
| Por filtro: bits por item real | tamanho ÷ chaves distintas | F1: 16,55. Nos filtros minúsculos fica bem acima de `c`, por causa do mínimo 3 × 5 × 7 |
| Por filtro: *fill ratio* | fração de bits acesos, medida e esperada | F1: 5,87% medido, 5,86% esperado. Se ficassem longe, o hash não estaria espalhando bem |
| Tabela: capacidade, bytes, probes | tamanho e comprimento das filas | 9.291.102 slots, 106 MiB, média de 1,50 probe |
| Validação | consultas idênticas ao gabarito ÷ total | **10.000.000 / 10.000.000** nas duas cargas |
| Fração sem rota | quantas consultas deram `NO_ROUTE` | 0% na synthetic, 26,85% na random |
| Tempo: mediana e IQR | ver abaixo | só na build de release |
| Vazão | milhões de consultas por segundo (Mlookups/s) | o número que a GPU vai tentar bater |

**Mediana de 30 e IQR.** O tempo de um programa varia de uma execução para outra, porque o sistema operacional faz outras coisas ao mesmo tempo. Então rodamos 30 vezes, depois de algumas rodadas de aquecimento, e reportamos a **mediana**, o valor do meio, que não é distorcida por uma execução azarada. O **IQR** (intervalo interquartil) é a distância entre o 1º e o 3º quartil, e mostra o quanto as medições variaram.

**Taxa de falsos positivos.** Definição do projeto: de todas as vezes em que os oito filtros disseram "talvez", em que fração a tabela respondeu "não existe"? Esse número sai da build de estatísticas (`make stats`), que conta eventos dentro do lookup. **Builds com contadores nunca são cronometradas**, porque contar deixa o programa mais lento.

### 10.1 A saída real, comentada

Relatório dos filtros e da tabela (`./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin`):

```text
Expansion (D1b): 1160795 prefixes -> 5688683 raw -> 4645551 unique entries (x4.00)
  /8: 16 | /16: 33937 | /24: 4498066 | /32: 113532
ipBF filters (target 16.00 bits/item, filter seed 42):
  filter distinct keys     x     y     z        bytes  bits/item       fill   expected
  F1           4645551   103   107   109      9610312      16.55    5.8665%    5.8635%
  F2            179037    31    37    41       376216      16.81    5.7702%    5.7751%
  F3             54312    23    29    31       165416      24.37    4.0239%    4.0211%
  F4               259     3     5     7          840      25.95    3.7946%    3.7808%
  R1           4645551   103   107   109      9610312      16.55    5.8668%    5.8635%
  R2           4533593   103   107   109      9610312      16.96    5.7293%    5.7263%
  R3             61576    23    29    31       165416      21.49    4.5476%    4.5465%
  R4               541     5     7    11         3080      45.55    2.1672%    2.1717%
  total filter bytes: 29541904 (28.17 MiB)
Hash table (table seed 1042): 9291102 slots x 12 B = 111493224 bytes (106.33 MiB), load factor 0.5000
  probes to find a stored key: average 1.500, maximum 47
```

O que dá para ler aí:

- **Só três filtros são grandes:** F1, R1 e R2, com 9,6 MB cada. Os outros cinco somam menos de 1 MB. F4 tem apenas 259 chaves distintas e ocupa 840 bytes.
- **O hash espalha bem:** em todos os filtros o *fill* medido bate com o esperado até a segunda casa decimal.
- **O "cerca de 16 bits por item" é aproximado:** os primos consecutivos dão saltos, então F1 ficou com 16,55 e os filtros pequenos com bem mais.
- **A tabela se comporta como a teoria diz:** média de 1,500 probe por chave guardada, igual ao 1,5 da seção 7.4.

Contadores da build de estatísticas (`make stats`), carga `synthetic`, 10 milhões de consultas. Cada linha é uma rodada, cada coluna diz em qual filtro a corrente parou:

```text
round         F1         F2         F3         F4         R1         R2         R3         R4     passed
/32      9396045     547329       5622          0      29854       1725        103          4      19318
/24       114384          0          0          0       6462        406         21          0    9859410
/16          101          0          0          0          3          0          0          0     121177
/8             0          0          0          0          0          0          0          0        104
```

- **F1 faz quase todo o trabalho.** Na rodada /32 ele barra 94% das consultas na primeira leitura (9.396.045 de 10 milhões). É o que a seção 3.4 prevê: com 5,87% dos bits acesos, uns 6% passam por engano.
- **F2, F3 e F4 não barram ninguém nas rodadas /24, /16 e /8** (as colunas de zeros). São as chaves constantes e os filtros saturados da seção 6.4, agora medidos.
- **98,6% das consultas terminam na rodada /24**, porque quase todas as entradas são /24.

| Medida | synthetic | random |
|---|---|---|
| Consultas idênticas ao gabarito | 10.000.000 / 10.000.000 | 10.000.000 / 10.000.000 |
| Sem rota | 0% | 26,85% |
| Palavras de filtro lidas por consulta | 9,08 | 8,51 |
| Vezes em que os 8 filtros disseram "talvez" | 10.000.009 | 7.315.703 |
| Dessas, falsos positivos | 9 | 332 |
| Taxa de falsos positivos | 0,00009% | 0,0045% |
| Probes na tabela por consulta | 1,49 | 0,86 |

A taxa de falsos positivos do conjunto dos oito filtros é muito baixa, mas **não é zero**: o "impraticável" do artigo vira "raro" quando se mede. E nenhum desses falsos positivos mudou uma resposta, porque a tabela conferiu todos.

**Tempo.** Base serial registrada em `results/e1.csv`: mediana de 30 execuções depois de 3 aquecimentos, com 10 milhões de consultas e a máquina sem outros programas em uso.

| Carga | Mediana | IQR | Vazão |
|---|---|---|---|
| synthetic | 6.775 ms | 657 ms | 1,48 Mlookups/s |
| random | 6.338 ms | 961 ms | 1,58 Mlookups/s |

O IQR é alto (10% a 15% da mediana) mesmo com a máquina ociosa. Olhando as 30 execuções em ordem, o tempo alterna entre dois patamares (cerca de 5,65 s e 6,8 s na synthetic) em ciclos de uns 50 segundos. A causa mais provável é o controle de energia e temperatura do notebook, que muda a frequência do processador; isso ainda não foi testado. Uma medição anterior, no mesmo dia, deu mediana de 4,8 s na synthetic. Por isso o *speedup* de cada versão em GPU deve ser calculado contra uma base serial medida **na mesma sessão**.

**E a trie do gabarito, é rápida?** Medida com o mesmo protocolo (`--time-truth`), na mesma sessão que o ipBF:

| Carga | Trie | ipBF serial |
|---|---|---|
| synthetic | 5.034 ms (1,99 Mlookups/s) | 7.065 ms (1,42 Mlookups/s) |
| random | 2.607 ms (3,84 Mlookups/s) | 6.756 ms (1,48 Mlookups/s) |

Na CPU a trie ganha: 1,4 vez na synthetic e 2,6 vezes na random. Ou seja, o ipBF serial é a base de comparação para a versão em GPU do mesmo algoritmo, mas não é o jeito mais rápido de fazer LPM numa CPU. A pergunta interessante passa a ser se o ipBF na GPU supera também a trie.

---

## 11. Mapa do código

Sugestão de ordem de leitura:

| Ordem | Arquivo | O que tem | Seções deste guia |
|---|---|---|---|
| 1 | `src/io.cuh` | leitura do `prefixes.txt` e do `queries.bin` (já existe) | 1 |
| 2 | `src/murmur3.cuh` | a função de hash | 2 |
| 3 | `src/ipbf.cuh` | chaves dos filtros, índice 3D, teste de bit, busca na tabela e `ipbf_lookup` | 4, 5, 6.5, 7 |
| 4 | `src/ipbf_build.cuh` | expansão, escolha dos primos, construção dos filtros e da tabela | 4.4, 6, 7 |
| 5 | `src/lpm_ref.cuh` | o gabarito: trie binária e força bruta | 9 |
| 6 | `src/selftest.cuh` | o autoteste com casos escolhidos a dedo | 9.4 |
| 7 | `src/bench.cuh` | repetições, mediana, IQR e gravação do CSV | 10 |
| 8 | `src/main.cu` | junta tudo: carrega, constrói, valida e mede | 0 |

Dois detalhes da estrutura:

- **Tudo é compilado como um arquivo só** (`src/main.cu`). Os `.cuh` são cabeçalhos com funções `inline`.
- Os itens 2 e 3 são o **código compartilhado**: as mesmas funções serão usadas pela CPU agora e pela GPU na v1.

---

## 12. A versão em GPU (v1)

Até aqui tudo rodou na CPU, uma consulta de cada vez. Esta seção explica o que é preciso saber para entender a **v1**: a mesma consulta, rodando na placa de vídeo. A boa notícia é que o algoritmo não muda em nada. O que muda é *quem* executa e *onde* os dados moram.

### 12.1 CPU e GPU: poucos especialistas ou uma multidão

Uma **CPU** é como uma equipe de 6 engenheiros muito bons: cada um resolve qualquer problema depressa, mas são só 6. Uma **GPU** é como um ginásio com milhares de estagiários: cada um é mais lento e só sabe seguir uma lista de instruções simples, mas todos trabalham ao mesmo tempo.

A GPU ganha quando o trabalho pode ser dividido em **muitas tarefas iguais e independentes**. O nosso caso é exatamente esse:

- cada consulta de IP não depende de nenhuma outra;
- durante as consultas ninguém escreve nos filtros nem na tabela, só lê. Não há risco de duas tarefas atrapalharem uma à outra.

Então a ideia da v1 cabe em uma frase: **uma thread da GPU para cada IP consultado**.

### 12.2 Host e device: duas casas, duas memórias

No vocabulário do CUDA, a CPU com sua memória RAM é o ***host***, e a GPU com sua memória própria (a VRAM, 4 GiB aqui) é o ***device***.

O ponto que mais confunde no começo: **as duas memórias são separadas**. Um vetor que está na RAM não existe para a GPU. É como ter dois escritórios em cidades diferentes: para o outro escritório trabalhar num documento, alguém precisa mandar uma cópia pelo correio.

```text
        HOST (CPU + RAM)                         DEVICE (GPU + VRAM)

  filtros e tabela  ───── cópia, uma vez só ─────►  filtros e tabela
  IPs a consultar   ───── H2D (host to device) ──►  IPs
                                                      │  kernel: milhões de
                                                      ▼  threads consultam
  resultados        ◄──── D2H (device to host) ───  resultados
```

- Os filtros e a tabela são construídos na CPU (seções 4 a 7) e copiados **uma única vez**.
- Para cada lote de consultas há três etapas: mandar os IPs (**H2D**), rodar o **kernel**, trazer os resultados (**D2H**).
- As cópias custam tempo. Por isso medimos as três etapas separadamente: um kernel rapidíssimo adianta pouco se a cópia for o gargalo.

No código, a memória da GPU é reservada com `cudaMalloc` e as cópias são feitas com `cudaMemcpy`. Um ponteiro devolvido por `cudaMalloc` é um **ponteiro de device**: a CPU não pode ler o que está lá, só a GPU.

### 12.3 Kernel, thread, bloco e grid

Um ***kernel*** é uma função que roda na GPU. Ela é marcada com `__global__`, e a diferença para uma função normal é que **milhares de cópias dela rodam ao mesmo tempo**, uma por thread. Todas executam o mesmo código; o que muda de uma para outra é só um número: *quem sou eu?*

As threads são organizadas em dois níveis:

- um **bloco** é um grupo de threads (na v1, 256);
- o **grid** é o conjunto de todos os blocos.

A chamada tem uma sintaxe própria, com os dois números entre `<<< >>>`:

```c
lookup_kernel<<<blocos, threads_por_bloco>>>(ips, n, out, view);
```

Dentro do kernel, cada thread descobre qual é a sua consulta com uma conta:

```c
int i = blockIdx.x * blockDim.x + threadIdx.x;   // meu número global
if (i >= n) return;                              // não há consulta para mim
out[i] = ipbf_lookup(view, ips[i]);              // a MESMA função da versão serial
```

**Exemplo na mão:** 10 consultas, blocos de 4 threads. Precisamos de `ceil(10 / 4) = 3` blocos, ou seja, 12 threads.

```text
bloco 0            bloco 1            bloco 2
thread 0 1 2 3     thread 0 1 2 3     thread 0 1 2 3
i =    0 1 2 3     i =    4 5 6 7     i =    8 9 10 11
                                              │ │  └──┴── i >= 10: saem sem fazer nada
                                              └─┴── últimas consultas
```

A thread 1 do bloco 2 calcula `i = 2 · 4 + 1 = 9` e atende a consulta 9. As duas últimas threads calculam 10 e 11, veem que não existe consulta com esse número e saem. Aquele `if (i >= n) return;` não é enfeite: sem ele, essas threads leriam e escreveriam fora dos vetores.

Repare na terceira linha do kernel. É a função `ipbf_lookup` da seção 6.5, a mesma que a CPU usa. Isso é possível porque ela foi marcada com `__host__ __device__`, que diz ao compilador: "compile esta função para a CPU *e* para a GPU". A v1 não reescreve o algoritmo, só muda quem o chama.

O kernel recebe um `IpbfView`: uma estrutura pequena com dois ponteiros (filtros e tabela), as dimensões dos oito filtros, a capacidade da tabela e as sementes. Na CPU os ponteiros apontam para a RAM. Na GPU, a mesma estrutura é preenchida com ponteiros de device.

### 12.4 Warps e divergência

Há um terceiro nível, que o programador não escolhe mas que importa muito para o desempenho. Dentro de um bloco, a GPU executa as threads em grupos de **32**, chamados ***warps***. As 32 threads de um warp andam juntas: **executam a mesma instrução no mesmo instante**.

Pense numa turma de 32 alunos fazendo ginástica com um único instrutor: todos fazem o mesmo movimento ao mesmo tempo. Agora o instrutor diz "quem tem cabelo curto faz polichinelo, quem tem cabelo comprido faz agachamento". Ele não consegue comandar os dois grupos de uma vez. Primeiro comanda os polichinelos, enquanto os outros ficam parados, depois os agachamentos, enquanto os primeiros esperam. O tempo total é a soma dos dois.

Isso é a **divergência**: quando threads do mesmo warp tomam caminhos diferentes num `if`, o warp executa um caminho de cada vez, e as threads que não estão naquele caminho ficam ociosas.

O ipBF é cheio de saídas antecipadas, e as tabelas da seção 10.1 mostram onde cada consulta para:

- uma consulta que acha a rota na rodada /24 testa 1 filtro na /32 e mais 8 na /24;
- outra, no mesmo warp, pode parar em F1 quatro vezes seguidas e terminar sem rota;
- uma terceira pode descer até a rodada /8.

O warp só termina quando a **mais demorada** das suas 32 threads termina. As outras ficam esperando.

É por isso que esperamos mais divergência na carga `random` do que na `synthetic`. Na `synthetic`, 98,6% das consultas fazem o mesmo caminho (termina em /24), então as 32 threads de um warp quase sempre andam juntas. Na `random`, as consultas se espalham por /24, /16, /8 e "sem rota". Medir esse efeito é o experimento E4.

### 12.5 Os tipos de memória da GPU

Na CPU você raramente pensa em onde um dado mora. Na GPU isso é uma decisão de projeto.

| Memória | Tamanho aqui | Velocidade | Quem enxerga | Analogia |
|---|---|---|---|---|
| **Registradores** | poucos por thread | a mais rápida | só a thread | o que você tem na mão |
| **Compartilhada** (*shared*) | 48 KiB por bloco | muito rápida | as threads do bloco | a mesa do grupo |
| **Constante** (`__constant__`) | 64 KiB | rápida, só leitura | todas as threads | um cartaz na parede da sala |
| **Global** | 4 GiB | a mais lenta | todas as threads | o arquivo no subsolo |

Entre o kernel e a memória global existe ainda uma **cache L2** de apenas **1 MiB**, que guarda os dados lidos há pouco.

Na v1 **tudo fica na memória global**: os filtros, a tabela, os IPs e os resultados. É a opção mais simples, e é o que "ingênuo" quer dizer no nome da versão. As versões seguintes vão mexer exatamente nisso. A seção 10.1 já mostrou que F4 tem 840 bytes e R4 tem 3 KB: são candidatos óbvios a morar na memória constante ou compartilhada.

### 12.6 Por que a memória deve ser o gargalo

Cada teste de filtro lê uma palavra de 8 bytes numa posição que veio de um hash, ou seja, imprevisível. Os três filtros grandes somam 28 MiB e a tabela tem 106 MiB. A cache L2 tem 1 MiB. Então a chance de a palavra pedida já estar na cache é pequena, e quase toda leitura vai até a memória principal da placa.

Há dois jeitos de a memória limitar um programa:

- **Por largura de banda:** a memória entrega um número máximo de bytes por segundo. Nesta placa o teto medido é de **92 GB/s**. Um programa que pede bytes nesse ritmo não fica mais rápido por mais que se otimize a conta.
- **Por latência:** cada leitura isolada demora um certo tempo para chegar. Um programa que faz poucas leituras, uma dependendo da outra, espera por cada uma, mesmo usando uma fração pequena da largura de banda.

O ipBF tem cara do segundo caso: a thread só sabe se vai ler F2 depois que a leitura de F1 voltou. Descobrir em qual dos dois casos o kernel está é o experimento E2. Para isso usamos o modelo da seção 10.1: cerca de 99 bytes pedidos por consulta na `synthetic` e 86 na `random`.

### 12.7 Como se mede tempo numa GPU

Aqui há uma pegadinha. Quando a CPU chama um kernel, a chamada **volta imediatamente**: a CPU só deixou o pedido na fila da GPU e seguiu em frente. Isso se chama execução **assíncrona**. Se você marcar o relógio da CPU antes e depois da chamada, vai medir o tempo de *fazer o pedido*, alguns microssegundos, e não o tempo do trabalho.

É como medir quanto tempo uma pizza leva para ficar pronta cronometrando só a ligação para a pizzaria.

A solução são os **eventos CUDA** (`cudaEvent`): marcas de tempo que entram na mesma fila da GPU. Coloca-se um evento antes e outro depois do kernel, espera-se a GPU chegar ao segundo, e pergunta-se a diferença. No projeto isso está embrulhado no `GpuTimer` (`src/cuda_utils.cuh`).

A v1 mede quatro tempos por repetição:

| Tempo | O que cobre |
|---|---|
| H2D | copiar os IPs da RAM para a GPU |
| kernel | as consultas em si |
| D2H | copiar os resultados de volta |
| total | as três etapas juntas, do começo ao fim |

E daí saem duas vazões: a **do kernel** (consultas ÷ tempo de kernel), que mostra do que a GPU é capaz, e a **de ponta a ponta** (consultas ÷ tempo total), que é o que um usuário de verdade perceberia. A comparação justa com a versão serial é a de ponta a ponta, porque a versão serial não precisa copiar nada.

### 12.8 A v1 passo a passo

1. A CPU carrega os dados, expande os prefixos e constrói os filtros e a tabela, como na v0.
2. A CPU calcula o gabarito e roda a versão serial, que é validada (seção 9).
3. Os filtros e a tabela são copiados para a GPU, uma vez (`DeviceIndex`, em `src/gpu.cuh`).
4. Os IPs são copiados para a GPU, o kernel roda, os resultados voltam (`GpuRun`).
5. **Validação:** o resultado da GPU tem de ser idêntico ao gabarito em 100% das consultas. Se não for, o programa mostra as diferenças e para, sem medir nada.
6. **Medição:** 3 aquecimentos e 30 repetições das etapas do item 4, com mediana e IQR de cada tempo.

Para rodar: `./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin --gpu`

Saída real, carga `synthetic`, 10 milhões de consultas:

```text
Validation: serial ipBF vs ground truth: 10000000 / 10000000 identical (100.0000%) | no route: 0 (0.00%)
Validation: GPU v1 vs ground truth: 10000000 / 10000000 identical (100.0000%) | 256 threads per block
GPU v1 over 30 runs after 3 warm-up(s), median ms (IQR):
  H2D 11.496 (2.660) | kernel 86.168 (0.545) | D2H 16.834 (2.293) | total 114.674 (2.390)
Throughput: kernel 116.052 Mlookups/s | end to end 87.204 Mlookups/s
```

Como ler:

- **As duas validações passaram.** A segunda linha é a da GPU: 100% idêntico ao gabarito.
- **O kernel leva 86 ms** para 10 milhões de consultas. A versão serial levou 7.201 ms na mesma sessão.
- **As cópias não são desprezíveis:** H2D e D2H somam 28 ms, um quarto do tempo total.
- **O kernel é muito estável** (IQR de 0,5 ms em 86), ao contrário da CPU. As cópias variam mais.

Resumo da sessão de medição (serial, trie e v1 medidos um depois do outro, 30 repetições cada):

| Carga | Serial | Trie | v1, ponta a ponta | v1, só kernel | Ganho sobre a serial | Ganho sobre a trie |
|---|---|---|---|---|---|---|
| synthetic | 7.201 ms | 5.257 ms | 114,7 ms | 86,2 ms | 63 vezes | 46 vezes |
| random | 4.654 ms | 1.411 ms | 99,9 ms | 73,5 ms | 47 vezes | 14 vezes |

Os ganhos são de ponta a ponta, com as cópias incluídas. Três observações:

- **A GPU supera também a trie**, que era a dúvida deixada pela seção 10.1.
- **O ganho depende da carga**, e parte disso vem da CPU, não da GPU: nessa sessão a versão serial rodou a carga `random` no "patamar rápido" da máquina (4,65 s, bem estável) e a `synthetic` no lento.
- **A carga `random` foi a mais rápida no kernel**, e não a mais lenta, como a seção 12.4 fazia esperar por causa da divergência. Uma explicação possível é que ela faz menos leituras por consulta (8,5 palavras de filtro e 0,86 probe, contra 9,1 e 1,49). Quanto a divergência custa de verdade só o experimento E4 vai dizer.

Uma conferência independente: o `nvprof`, rodando no Windows, mediu o mesmo kernel em 77,3 ms, e os eventos CUDA, na mesma execução, em 77,4 ms. As duas formas de medir concordam.

### 12.9 E se o kernel acessar memória errada?

Na CPU, ler fora de um vetor costuma derrubar o programa na hora. Na GPU, muitas vezes o kernel continua rodando e devolve lixo, ou corrompe outro dado em silêncio. Para pegar esse tipo de erro existe o `compute-sanitizer`, uma ferramenta da NVIDIA que acompanha cada acesso à memória feito pelo kernel e avisa quando algum cai fora do que foi reservado. No projeto ele roda com `make memcheck`, sobre a compilação de depuração. É lento, então usamos um lote pequeno de consultas.

---

## 13. O que as medições dizem sobre a v1

A v1 é rápida, mas *por que* ela leva 87 ms e não 40? Antes de otimizar, medimos. Esta seção mostra cada experimento, como ler o gráfico e o que ele ensina. As figuras ficam em `results/plots/` e são geradas com `make plots`.

### 13.1 Como as medições foram feitas

Um script (`scripts/sweep.py`) roda o programa muitas vezes, mudando uma coisa de cada vez: o tamanho do lote, o tamanho do bloco, o tamanho dos filtros, o tamanho da tabela. Foram 156 configurações, cada uma com 30 repetições, com a máquina parada.

Além do tempo, usamos os **contadores dentro do kernel**. O kernel instrumentado conta, para cada etapa da consulta, quantas threads chegaram ali. Duas conferências dão confiança nesses números:

- os contadores da GPU são **idênticos** aos da CPU (as mesmas consultas, o mesmo código);
- em cada etapa, as threads ativas somadas batem com o número de consultas que chegaram àquela etapa.

### 13.2 Tamanho do lote (E1): a GPU precisa de volume

![Vazão por tamanho de lote](../results/plots/e1_vazao.png)

- As linhas da **CPU são planas**: 1,4 a 1,6 milhão de consultas por segundo na versão serial, não importa o tamanho do lote.
- A linha tracejada (só o kernel) também é quase plana, acima de 100 milhões por segundo. A placa trabalha no mesmo ritmo com lotes pequenos ou grandes.
- A linha cheia da v1 (ponta a ponta) **sobe com o lote**: de 26 milhões por segundo com 10 mil consultas para mais de 80 milhões com 10 milhões.

O motivo está na figura seguinte. Usar a GPU tem um custo fixo (chamar o kernel, iniciar as cópias, esperar) de alguns décimos de milissegundo. Num lote de 10 mil consultas, o kernel em si é só um quarto do tempo. Num lote de 10 milhões, é quase três quartos.

![Divisão do tempo](../results/plots/e6_etapas.png)

| Lote | Ganho sobre a serial (synthetic / random) | Ganho sobre a trie |
|---|---|---|
| 10 mil | 17 / 10 vezes | 11 / 3 vezes |
| 1 milhão | 54 / 51 vezes | 39 / 19 vezes |
| 10 milhões | 60 / 67 vezes | 42 / 24 vezes |

**Lição:** a GPU vale a pena já com lotes pequenos, mas só mostra tudo o que pode com lotes grandes. E um quarto do tempo, no lote grande, são cópias: é o alvo da v5.

### 13.3 Tamanho do bloco (E5): não faz diferença

![Tempo por tamanho de bloco](../results/plots/e5_bloco.png)

De 64 a 1.024 threads por bloco, o kernel leva de 86 a 88 ms na `synthetic`. A linha é reta.

A explicação é a **ocupação**: quantas threads a placa mantém em execução ao mesmo tempo. Cada multiprocessador da GTX 1050 Ti comporta 2.048 threads. O kernel da v1 usa poucos registradores (28 por thread), então a placa consegue encher essas 2.048 vagas com qualquer tamanho de bloco: 32 blocos de 64, ou 2 blocos de 1.024. A ocupação já é de 100%.

**Lição:** a etapa v4 do plano (ajustar bloco e ocupação) não tem o que ganhar na v1. Fica registrada como "medido, sem efeito".

### 13.4 Divergência (E4): metade do warp fica parada

![Threads ativas por etapa](../results/plots/e4_threads_ativas.png)

Cada quadrado é uma etapa da consulta (um filtro, ou a tabela) numa rodada. O número é quantas das 32 threads de um warp estão trabalhando ali, em média.

- **`synthetic`:** a rodada /24 fica quase toda em 31,6. Como quase todas as consultas acham a rota na /24, as 32 threads andam juntas. Média geral: 22 de 32 (70%).
- **`random`:** depois do F1, sobram 10 a 14 threads por warp. As consultas se espalham. Média geral: 10,7 de 32 (**33%**).

Um detalhe que custa caro: na rodada /32, o F1 rejeita 94% das consultas, e sobram em média **2 threads** por warp para o F2. Mas 86% dos warps ainda têm pelo menos uma thread ali. O warp inteiro executa aquela etapa por causa de 2 threads.

![Onde as rodadas param](../results/plots/e4_saidas.png)

### 13.5 Tamanho dos filtros (E3): filtros menores são mais rápidos

![Efeito do tamanho dos filtros](../results/plots/e3_filtros.png)

Variamos os bits por item de 1/16 a 64, o que leva os filtros de 0,2 MiB a 110 MiB.

- **Na GPU (linha azul), quanto menor o filtro, mais rápido.** Na `synthetic` o kernel cai de 87 ms (padrão, 16 bits) para 39 ms com filtros minúsculos, mesmo com **36% de falsos positivos**.
- **Na CPU (linha laranja) existe um meio-termo:** o melhor ponto é 2 bits por item, com os filtros em 3,5 MiB, cabendo na cache L3.

Isso parece contraditório: um filtro que erra muito não deveria ser pior? Lembre do que cada erro custa. Um falso positivo custa uma visita à tabela, cerca de 2 leituras. Um filtro preciso custa leituras em três filtros enormes (F1, R1 e R2), que nunca estão na cache. Na carga `synthetic`, o filtro preciso faz cerca de 5,5 leituras "caras" por consulta; o filtro inútil faz cerca de 3, todas na tabela.

**Lição:** com 16 bits por item, os filtros são grandes demais para esta placa. O valor de `c` passa a ser uma escolha a fazer com dados, e não um número fixo.

### 13.6 Encolhendo tudo (E3b): o que é memória e o que é conta

O E3 mistura duas coisas (tamanho e falsos positivos). Para separar, encolhemos a **tabela de rotas inteira**: ficamos com 1 prefixo em cada 4, 16, 64, 256, 1.024. Filtros e tabela encolhem juntos, até caberem com folga na cache.

![Custo por etapa conforme a memória total](../results/plots/e3b_memoria.png)

O gráfico de cima mostra quanto tempo a GPU gasta por **etapa de warp** (um warp executando um teste de filtro).

- Enquanto a estrutura é pequena, o custo fica em **5 nanossegundos**, e não muda com o tamanho. É o custo das contas: um hash, três divisões e um desvio, para o warp inteiro.
- No tamanho real, sobe para 8 ns na `random` e 19 ns na `synthetic`. A diferença é a memória.

É tentador concluir daí que o tempo do kernel é a soma de duas parcelas, "contas" (5 ns por etapa) mais "memória" (o resto), e sair dividindo: tantos por cento de um, tantos do outro. **Essa conta está errada**, e a seção 14 mostra por quê: quando otimizamos as contas, o tempo no tamanho real não mudou. As duas coisas não se somam. Enquanto umas threads esperam a memória, outras fazem contas, e no tamanho real quem manda é a espera.

O que este gráfico mostra de sólido é outra coisa: o custo por etapa cresce com o tamanho da estrutura, e não há degrau em 1 MiB, o tamanho da cache L2. Ele só sobe acima de umas dezenas de MiB.

O gráfico de baixo é a CPU: 13 ns por leitura quando tudo cabe na cache, 65 a 73 ns no tamanho real. Na versão serial, cerca de **80% do tempo é espera por memória**. Isso responde a uma das hipóteses da seção 10.1 sobre por que ela perde para a trie.

### 13.7 Falsos positivos (E7): três filtros, não oito

![Falsos positivos medidos e estimados](../results/plots/e7_falsos_positivos.png)

A linha azul é a chance, medida, de uma chave ausente passar pelos oito filtros na rodada /24. A laranja é uma estimativa que considera **só F1, R1 e R2**. A verde é a estimativa "oito filtros independentes".

A medida acompanha a linha laranja em todos os tamanhos e fica várias ordens de grandeza acima da verde. É a confirmação, agora com 11 pontos, do que a seção 10.1 mostrava com um: na prática, o ipBF filtra como três filtros.

### 13.8 Largura de banda (E2)

A primeira ideia foi comparar o kernel com o teto de 92 GB/s da placa, medido com um SAXPY. O kernel pede 11 a 12 GB/s, bem abaixo disso, e a conclusão parecia ser "não é a memória que limita".

A comparação estava errada, e vale entender o motivo. O SAXPY lê a memória **em sequência**, um dado depois do outro. A consulta lê posições **sorteadas por um hash**. São dois regimes muito diferentes para a memória, como a diferença entre ler um livro inteiro e consultar mil palavras soltas num dicionário. O teto certo é o de leituras aleatórias, e ele está na seção 14.4.

### 13.9 Resumo: o que as medições da v1 sugeriam

| Ideia | O que os dados da v1 diziam |
|---|---|
| Escolher melhor o `c` (bits por item) | Ganho imediato, sem mudar código: com `c = 2` o kernel fica 18% a 25% mais rápido, com 0,4% a 3% de falsos positivos. |
| Contas mais baratas e menos etapas (v3) | Parecia o maior ganho, pelo "piso" de 5 ns por etapa. |
| Menos leituras caras (v2 e v3) | As leituras caras são F1, R1, R2 e a tabela. |
| Tamanho de bloco e ocupação (v4) | Sem efeito: a ocupação já é de 100%. |
| Cópias (v5) | 28% do tempo de ponta a ponta no lote de 10 milhões. |

A seção 14 conta o que aconteceu quando cada ideia foi implementada. Adiantando: a segunda linha estava errada, a primeira e a última estavam certas.

---

## 14. As versões otimizadas: o que funcionou e o que não

Depois de medir, implementamos todas as etapas do plano. Cada versão é a anterior mais uma mudança, e todas continuam testando os oito filtros na ordem do artigo (decisão D9) com 16 bits por item (decisão D10). Para escolher a versão: `--gpu v2`, `--gpu v3b`, e assim por diante.

### 14.1 O que cada versão muda

**v2: avisar que os dados não mudam.** O kernel só lê os filtros e a tabela. A função `__ldg` faz uma leitura "somente leitura", que avisa a placa de que ninguém vai escrever ali. Em placas antigas isso liberava um caminho de leitura mais rápido.

**v3a: guardar o que é pequeno em memória rápida.** As dimensões dos filtros e os dois filtros minúsculos (F4, com 840 bytes, e R4, com 3 KB) vão para a **memória constante**, o "cartaz na parede" da seção 12.5. Testamos também copiá-los para a memória compartilhada de cada bloco.

**v3b: resto de divisão sem dividir.** Cada teste de filtro calcula três restos (`h % x`, `h % y`, `h % z`). Dividir é uma das contas mais lentas que existem. Mas dá para obter o mesmo resto com duas multiplicações, se guardarmos de antemão o "inverso" do divisor.

A ideia, com `1000 % 7`:

```text
de antemão:   m = 2^32 / 7 = 613566756      guardado junto com o filtro
quociente:    q = (1000 × m) / 2^32 = 142   uma multiplicação (dividir por 2^32 é só pegar a metade alta)
resto:        r = 1000 − 142 × 7 = 6        outra multiplicação
conferindo:   1000 % 7 = 6
```

O quociente estimado pode ficar 1 abaixo do verdadeiro, e nesse caso o resto sai maior que o divisor; uma comparação conserta. O autoteste confere que o resultado é idêntico ao de `%` para todos os divisores que o programa usa. Função: `ipbf_fastmod` em `src/ipbf.cuh`.

**v3c: compactação.** Lembra da seção 13.4? Depois do F1, sobram 2 threads por warp, mas o warp inteiro continua trabalhando por causa delas. A ideia da compactação é reorganizar a fila. Dentro de cada bloco, as consultas que ainda não terminaram anotam seu número numa lista em memória compartilhada. Aí as *primeiras* threads do bloco pegam uma consulta cada, e os warps restantes ficam sem nada para fazer.

É como um supermercado com 8 caixas e uma ou duas pessoas em cada fila: junta-se todo mundo em 1 ou 2 filas cheias e fecham-se os outros caixas. Cada consulta continua passando pelos mesmos filtros, na mesma ordem. Só muda *qual thread* cuida dela.

**v4: tamanho do bloco.** Repetir o experimento E5 nos kernels da v3.

**v5a: memória fixada (*pinned*).** A memória comum de um programa pode ser movida pelo sistema operacional a qualquer momento. Por isso, para copiar da RAM para a GPU, o driver primeiro copia os dados para uma área dele, e só depois manda para a placa: duas cópias. Memória **fixada** é memória que o sistema promete não mover. A cópia vai direto.

**v5b: *streams*.** Uma *stream* é uma fila de trabalho da GPU. Com várias, dá para dividir o lote em pedaços e fazer a cópia de um pedaço enquanto o kernel processa outro, como uma linha de montagem.

### 14.2 O resultado no tamanho real

![Tempo por versão](../results/plots/versoes_tempo.png)

Todas as versões foram medidas na mesma sessão, três vezes cada, intercaladas. Tempo de ponta a ponta para 10 milhões de consultas (entre parênteses, só o kernel):

| Versão | synthetic | random |
|---|---|---|
| v1 | 99,8 ms (75,9) | 88,5 ms (66,1) |
| v2 | 99,7 ms (75,8) | 89,0 ms (66,0) |
| v3a | 99,9 ms (75,6) | 88,5 ms (65,7) |
| v3b | 99,7 ms (75,8) | 87,8 ms (65,5) |
| v3c | 99,9 ms (76,3) | 92,4 ms (69,3) |
| v5a | **83,0 ms** (75,8) | **73,7 ms** (65,5) |
| v5b | 84,6 ms | 74,1 ms |

- **v2, v3a e v3b não mudaram nada**: o kernel varia 1% ou menos.
- **v3c ficou mais lenta**, até 5% na `random`.
- **v5a foi a única que ganhou**: 17% a menos de ponta a ponta.
- **v5b não acrescentou nada** à v5a.

Quatro otimizações clássicas de GPU, quatro resultados nulos. Por quê?

### 14.3 A pista: com a tabela pequena, elas funcionam

Repetimos a medição com tabelas de rotas menores (como na seção 13.6).

![Tempo em relação à v1 conforme o tamanho da tabela](../results/plots/e3v_tamanho.png)

O gráfico mostra o tempo de cada versão dividido pelo da v1. Abaixo de 1 é mais rápido.

- Com a tabela pequena (à esquerda), **a v3a é 25% mais rápida e a v3b chega a ser duas vezes mais rápida**. As otimizações fazem exatamente o que deveriam.
- Conforme a tabela cresce, as linhas sobem em direção a 1. No tamanho real (à direita), o ganho sumiu.

Então as otimizações não estão erradas. Elas aceleram as **contas**. Só que, no tamanho real, as contas não são o que segura o kernel.

### 14.4 O teto: leituras aleatórias

Se não são as contas, é a memória. Para ter certeza, medimos a placa diretamente com um programa mínimo, sem ipBF nenhum: milhões de threads fazendo leituras em posições sorteadas de um vetor (`make check`).

| Tamanho do vetor | Leituras aleatórias por segundo |
|---|---|
| 0,5 MiB (cabe na cache) | 10,4 bilhões |
| 4 MiB | 1,24 bilhão |
| 32 MiB | 0,91 bilhão |
| 128 MiB | 0,89 bilhão |
| 256 MiB | 0,88 bilhão |

Quando o vetor não cabe na cache, a placa entrega **cerca de 0,9 bilhão de leituras aleatórias por segundo**, e ponto. Não importa como o código é escrito: esse é o limite do hardware. É 12 vezes menos do que com o vetor na cache.

Agora contamos as leituras da v1 que caem fora da cache: as dos três filtros grandes (F1, R1 e R2) e as da tabela. Os contadores dão cerca de 55 milhões por lote, nas duas cargas.

![Leituras fora da cache da v1 e o teto da placa](../results/plots/e2_banda.png)

**A v1 já trabalha a 82% do teto na carga `synthetic` e a 93% na `random`.** Não há espaço para ir mais rápido sem fazer menos leituras. Isso explica tudo de uma vez:

- contas mais baratas não ajudam, porque as threads esperam a memória de qualquer jeito;
- a compactação não ajuda, porque não diminui o número de leituras;
- o tamanho do bloco não ajuda, pelo mesmo motivo;
- filtros menores **ajudam** (seção 13.5), porque aí as leituras de filtro passam a caber na cache.

E corrige a seção 13.8: comparado com o teto certo, o kernel está sim no limite da memória.

### 14.5 Compactação: funcionou, e não adiantou

![O que a compactação mudou](../results/plots/v3c_compactacao.png)

Este é o resultado mais instrutivo. Olhe os três painéis:

1. **Threads ativas por warp:** na `random`, subiram de 10,7 para 25,8 de 32. A compactação fez o que prometia.
2. **Etapas executadas por warps:** caíram de 8,6 milhões para 3,6 milhões. Menos da metade do trabalho de "contas".
3. **Tempo do kernel:** não caiu. Subiu um pouco.

E os contadores da versão compactada são **idênticos** aos da versão serial: cada consulta passou exatamente pelos mesmos testes. A otimização está correta e atinge a métrica que mirava. Ela só mirava a métrica errada. O pequeno aumento de tempo vem do custo de organizar as listas: as threads de um bloco precisam esperar umas pelas outras várias vezes.

A lição vale para qualquer otimização: **melhorar uma métrica intermediária não garante melhorar o tempo**. Só o gargalo importa.

O tamanho do bloco (v4) continuou sem efeito nos kernels novos, com uma exceção para pior: a v3c com blocos de 1.024 threads ficou bem mais lenta na `random` (120 ms).

### 14.6 Cópias: memória fixada sim, streams não

Com memória fixada, cada cópia de 40 MB caiu de cerca de 12 ms para 3,3 ms. É o ganho de 17% da v5a.

As streams não ajudaram. Depois da memória fixada, as cópias somam menos de 7 ms num total de 83, então há pouco a sobrepor. E pedaços pequenos pioram: com pedaços de 250 mil consultas o total sobe para 92 ms na `synthetic`, porque cada pedaço paga o custo fixo de uma chamada (seção 13.2).

### 14.7 O slot de 16 bytes

A decisão D7 tinha deixado em aberto o formato do escaninho da tabela. Com 12 bytes, um em cada quatro escaninhos fica "partido" entre dois blocos de 32 bytes da memória, e lê-lo custa duas buscas. Com 16 bytes (4 de enchimento) isso nunca acontece.

Medido: o kernel fica **3% mais rápido** nas duas cargas. É pouco, mas é coerente com tudo acima: é a única mudança de layout que reduz leituras fora da cache. O preço é uma tabela 33% maior (142 MiB em vez de 106) e uma versão serial 2% a 4% mais lenta. Fica disponível como opção de compilação (`make slot16`); as comparações entre versões continuam em 12 bytes.

### 14.8 Resultado final

![Speedup por tamanho de lote](../results/plots/e1_speedup.png)

Com 10 milhões de consultas, na mesma sessão:

| | synthetic | random |
|---|---|---|
| ipBF serial | 5.073 ms | 4.829 ms |
| Trie | 3.176 ms | 1.454 ms |
| v1 | 99,8 ms | 88,5 ms |
| v5a (final) | 83,0 ms | 73,7 ms |
| Ganho da v5a sobre a serial | **61 vezes** | **65 vezes** |
| Ganho da v5a sobre a trie | 38 vezes | 20 vezes |

O que aprendemos, em ordem de importância:

1. **Paralelizar deu quase todo o ganho.** Da serial para a v1: 51 a 55 vezes. De todas as otimizações juntas: mais 1,2 vez.
2. **O gargalo é o número de leituras fora da cache.** A placa faz 0,9 bilhão por segundo, e a consulta do ipBF, com filtros de 16 bits, precisa de 5,5 por IP.
3. **Só o que diminui essas leituras acelera o kernel:** filtros menores (seção 13.5) e o slot de 16 bytes.
4. **Medir antes de otimizar não basta: é preciso medir a coisa certa.** A primeira leitura dos dados (seção 13.6) apontava para as contas. Foi implementando e medindo de novo que o engano apareceu.

Uma observação sobre as medições: a própria GPU muda de ritmo entre sessões. O kernel da v1 levou 84 ms numa sessão e 76 ms em outra, no mesmo dia. Por isso todas as comparações acima foram feitas na mesma sessão, com as versões intercaladas.

---

## 15. E se não houvesse filtros? (experimento E10)

### 15.1 A pergunta

A seção 14 terminou com uma conclusão incômoda: no tamanho real, o que segura o kernel são as leituras fora da cache, e três dessas leituras por rodada vêm justamente dos **filtros** (F1, R1 e R2, com 9,6 MB cada, contra 1 MiB de cache).

Lembre para que serve o filtro (seção 3): ele é o porteiro barato que evita uma ida cara até a tabela. Mas aqui o porteiro ficou tão caro quanto a ida: ler uma palavra de um filtro que não cabe na cache custa o mesmo que ler um escaninho da tabela.

Então vale a pergunta: **e se a gente dispensar o porteiro e for direto à tabela?**

### 15.2 O que foi construído

Uma consulta **só com a tabela**: as mesmas quatro rodadas (/32, /24, /16, /8), a mesma chave (endereço, comprimento), a mesma tabela hash e a mesma função de busca. A única diferença é que nenhum filtro é testado.

```text
para L em 32, 24, 16, 8:
    chave = (ip com os bits depois de L zerados, L)
    se a tabela hash tem a chave:          ← sem perguntar aos filtros
        devolve o next hop
devolve NO_ROUTE
```

A resposta é sempre a mesma da versão com filtros, porque a palavra final já era da tabela.

Isso **não é uma versão do ipBF**. É o que se chama de **ablação**: tirar uma peça para medir quanto ela vale. As versões v1 a v5 continuam testando os oito filtros (decisão D9). No código é uma marca (`IPBF_NOFILTER`) na mesma função `ipbf_lookup`. Os nomes nos resultados são `serial-table` (CPU, opção `--table-only`) e `v1-table` (GPU, opção `--gpu v1-table`).

### 15.3 A conta antes de medir, e a correção da conta

A aposta era: sem filtros, cada rodada custa **uma** leitura fora da cache, em vez de três ou quatro.

Os contadores mostraram que a conta estava otimista. Uma busca que **não encontra** a chave não lê um escaninho só: ela anda pela fila de vizinhos até achar um vazio (seção 7.2), em média 2,5 escaninhos com a tabela pela metade. E, sem filtros, a maioria das buscas é desse tipo.

Há um detalhe a favor: escaninhos vizinhos ficam colados na memória, e a placa busca a memória em blocos de 32 bytes (**setores**). Dois escaninhos lidos em seguida costumam vir no mesmo bloco. Contando blocos, e não escaninhos:

| Por consulta | synthetic, com filtros | synthetic, só tabela | random, com filtros | random, só tabela |
|---|---|---|---|---|
| Rodadas executadas | 2,01 | 2,01 | 3,05 | 3,05 |
| Buscas na tabela | 1,00 | 2,01 | 0,73 | 3,05 |
| Escaninhos lidos | 1,49 | 4,02 | 0,86 | 6,75 |
| Leituras fora da cache | **5,45** | **3,01** | **5,55** | **4,66** |

A primeira linha é a conferência de que o experimento está certo: as duas consultas executam exatamente o mesmo número de rodadas (20.102.068 na `synthetic` e 30.479.940 na `random`), porque nas duas uma rodada só acontece se as anteriores não acharam nada.

A última linha é a que importa. Sem filtros há menos leituras caras nas duas cargas, mas a economia é bem diferente: 45% na `synthetic` e 16% na `random`.

### 15.4 O resultado

![Tempo com e sem filtros no tamanho real](../results/plots/e10_tempo.png)

Tudo medido na mesma sessão, com 10 milhões de consultas:

| | synthetic | random |
|---|---|---|
| ipBF serial | 5.522 ms | 4.979 ms |
| Serial só tabela | 1.390 ms | 2.314 ms |
| Trie | 3.336 ms | 1.446 ms |
| GPU v1 (com filtros) | 99,9 ms (kernel 75,8) | 90,3 ms (kernel 65,9) |
| GPU só tabela | 65,0 ms (kernel 38,9) | 87,2 ms (kernel 64,8) |

- **Na `synthetic` a aposta deu certo:** o kernel fica quase duas vezes mais rápido (75,8 → 38,9 ms).
- **Na `random` não mudou quase nada:** 65,9 → 64,8 ms, menos de 2%.
- **Na CPU os filtros custam muito mais do que economizam:** a versão serial sem filtros é 4 vezes mais rápida na `synthetic` e 2,2 vezes na `random`. Na `synthetic` ela passa até a trie.

Por que a diferença entre as cargas? Na `synthetic` quase toda consulta acha a rota na segunda rodada. Com filtros, isso custa F1 na /32 e depois F1, R1, R2 e a tabela na /24. Sem filtros, são duas idas à tabela. Na `random` as consultas fazem três rodadas em média, quase todas sem achar nada, e aí o filtro tem seu melhor momento: um "não" do F1 custa uma leitura, enquanto uma busca fracassada na tabela custa uma leitura e meia.

### 15.5 O cruzamento

![Tempo do kernel com e sem filtros conforme o tamanho da tabela](../results/plots/e10s_tamanho.png)

Repetindo com tabelas menores (como nas seções 13.6 e 14.3), aparece o quadro completo:

- **Com a tabela pequena, os filtros ganham de longe:** 12,6 ms contra 52,4 ms. É o regime em que o filtro foi pensado: ele cabe na cache, um "não" custa quase nada, e a consulta acaba ali.
- **As linhas só se encontram no tamanho real.** Na `synthetic` elas se cruzam e a versão sem filtros passa à frente; na `random` elas empatam.

Esse é o resultado que resume o projeto inteiro: **o filtro de Bloom vale a pena enquanto cabe na cache.** Com 16 bits por item e 4,6 milhões de entradas, nesta placa, ele não cabe.

A versão sem filtros fica surpreendentemente lenta com a tabela pequena, e o motivo provável é a divergência (seção 12.4): na fila de vizinhos da tabela, cada thread anda um número diferente de passos, e as threads de um warp se espalham. O kernel instrumentado mostra só 3 a 8 threads ativas de 32. Essa explicação não foi testada, e o número é frágil, como conta a próxima seção.

### 15.6 Uma lição sobre medir

Para contar os blocos de memória, o primeiro impulso foi pôr um contador dentro do kernel. Com ele, a média de threads ativas da versão sem filtros na `random` era de **24 de 32**. Tirando o contador de dentro do kernel, a mesma medida deu **3,2 de 32**. As consultas eram as mesmas e os outros contadores também.

O contador mudava o que estava sendo medido: com aquele código a mais, o compilador organizava o laço de busca de outro jeito, e as threads do warp passavam a andar juntas. Por isso a contagem de blocos é feita só na CPU (o número de blocos lidos é uma propriedade das consultas, não de onde elas rodam).

Duas coisas para guardar:

1. **Um instrumento de medida pode alterar o que mede.** O kernel com contadores é outro programa. A tabela de divergência dele é uma indicação sobre o kernel cronometrado, não uma medida dele.
2. **Uma hipótese se confere com um contador antes de se confiar nela.** "Uma leitura por rodada" virou "um bloco e meio por busca" assim que foi contado.

### 15.7 O que isso muda, e o que não muda

- O **ipBF fiel ao artigo** continua sendo o objeto do trabalho, e seus resultados (seção 14) não mudam.
- O experimento responde a uma pergunta sobre ele: nesta placa, com esta tabela e estes parâmetros, **os filtros não se pagam**. Na melhor hipótese empatam (carga `random`), e na CPU perdem sempre.
- Isso vale para filtros de 16 bits por item. A seção 13.5 já mostrava que filtros menores, que cabem na cache, mudam a conta.

---

## 16. Glossário

| Termo | Significado |
|---|---|
| **ASN** | número que identifica uma organização na internet. Aqui faz o papel de next hop. |
| **Ablação** | experimento em que se tira uma peça de um sistema para medir quanto ela contribui. |
| **Bits por item (`c`)** | tamanho do filtro em bits dividido pelo número de chaves distintas. |
| **Bloco (*block*)** | grupo de threads da GPU lançado junto. Na v1 tem 256 threads. |
| **Bloom filter** | vetor de bits que responde "não, com certeza" ou "talvez". |
| **CIDR** | a notação `endereço/comprimento`, como `10.1.0.0/16`. |
| **Compactação** | juntar numa lista os itens que ainda precisam de trabalho, para que poucas threads cheias os processem. |
| **Colisão** | duas chaves diferentes que caem na mesma posição. |
| **Divergência** | threads do mesmo warp seguindo caminhos diferentes; o warp executa um caminho de cada vez. |
| **Entrada (*entry*)** | o par (endereço, comprimento) depois da expansão. É a chave dos filtros e da tabela. |
| **Expansão de prefixos** | trocar um `/L` por vários prefixos do próximo comprimento em {8, 16, 24, 32}. |
| **Evento CUDA** | marca de tempo colocada na fila da GPU, usada para medir kernels e cópias. |
| **Falso positivo (FP)** | o filtro diz "talvez" para algo que não está no conjunto. |
| ***Fill ratio*** | fração de bits acesos num filtro. |
| ***Forward* / *reverse*** | as duas ordens de leitura dos octetos (F1 a F4 e R1 a R4). |
| ***Ground truth*** | o gabarito: implementação independente e exata usada para conferir. |
| **H2D / D2H** | cópia de dados do host para o device, e de volta. |
| **Hash** | função que transforma bytes num número que parece aleatório, mas é determinístico. |
| ***Host* / *device*** | a CPU com a RAM, e a GPU com a VRAM. |
| **IQR** | intervalo interquartil, medida de variação das medições. |
| ***Kernel*** | função marcada com `__global__` que roda na GPU, uma cópia por thread. |
| ***Linear probing*** | na colisão, tentar o escaninho seguinte. |
| ***Load factor*** | fração de escaninhos ocupados na tabela hash. |
| **LPM** | *longest prefix match*: vale o prefixo mais longo que cobre o endereço. |
| **Máscara** | operação que zera os bits depois do prefixo. |
| ***Next hop*** | para onde o roteador manda o pacote. |
| **`NO_ROUTE`** | `0xFFFFFFFF`, a resposta para "nenhum prefixo cobre este IP". |
| **Ocupação** | fração das vagas de thread de um multiprocessador da GPU que o kernel consegue preencher. |
| **Memória fixada (*pinned*)** | memória do host que o sistema não move; permite copiar direto para a GPU. |
| **Octeto** | um dos quatro grupos de 8 bits do endereço IPv4. |
| **Prefixo** | os primeiros `L` bits de um endereço. Identifica um bloco. |
| ***Probe*** | cada escaninho visitado numa busca na tabela. |
| **RIB** | a tabela de rotas completa de um roteador. O RouteViews publica cópias. |
| **Rodada** | uma das até quatro tentativas de uma consulta: /32, /24, /16, /8. |
| **Setor** | bloco de 32 bytes em que a memória da GPU é buscada. |
| ***Seed*** | número que parametriza o hash. Seeds diferentes dão hashes sem relação entre si. |
| ***Stream*** | fila de trabalho da GPU; filas diferentes podem andar ao mesmo tempo. |
| **Teto de leituras aleatórias** | quantas leituras em posições sorteadas a placa consegue fazer por segundo: cerca de 0,9 bilhão fora da cache. |
| **Trie** | árvore em que cada nível corresponde a um bit (ou símbolo) da chave. |
| **VRAM** | a memória própria da placa de vídeo. |
| ***Warp*** | grupo de 32 threads da GPU que executam a mesma instrução juntas. |
| ***Workload*** | o conjunto de consultas usado num experimento (synthetic ou random). |

---

## 17. Perguntas de revisão

Tente responder antes de abrir cada resposta.

**1.** Na tabela de brinquedo, qual é o next hop de `10.1.5.200`?

<details><summary>Resposta</summary>

300. Os prefixos /8, /16 e /22 cobrem o IP. O /23 não cobre, porque `10.1.6.0/23` vai de 10.1.6.0 a 10.1.7.255. O mais longo é o /22.
</details>

**2.** Os oito filtros disseram "talvez" para uma chave. Posso devolver o next hop direto?

<details><summary>Resposta</summary>

Não, por dois motivos. O filtro não guarda next hop nenhum, só bits. E o "talvez" pode ser um falso positivo. Quem confirma e fornece o next hop é a tabela hash.
</details>

**3.** Um filtro disse "não". Pode ser engano?

<details><summary>Resposta</summary>

Não. Bits só são ligados, nunca desligados. Se a chave tivesse sido inserida, o bit dela estaria ligado. Bloom filter não tem falso negativo.
</details>

**4.** Por que as dimensões de um filtro 3D não podem ser 7 × 7 × 11?

<details><summary>Resposta</summary>

Porque o andar e o corredor seriam os dois `h % 7`, sempre iguais. Só 7 × 11 = 77 das 539 salas seriam usadas, e o filtro teria muito mais falsos positivos do que o tamanho indica.
</details>

**5.** Em quais entradas o prefixo `192.168.0.0/14` é expandido?

<details><summary>Resposta</summary>

O próximo comprimento permitido é 16, então são `2^(16−14) = 4` entradas: (192.168.0.0, 16), (192.169.0.0, 16), (192.170.0.0, 16) e (192.171.0.0, 16).
</details>

**6.** Quantas entradas gera um único prefixo /25? E um /24?

<details><summary>Resposta</summary>

O /25 vai para /32 e gera `2^(32−25) = 128` entradas. O /24 já está numa fronteira de octeto e gera 1.
</details>

**7.** Dois prefixos, `20.0.0.0/20 → 7` e `20.0.8.0/21 → 9`, geram ambos a entrada (20.0.9.0, 24). Com qual next hop ela fica, e por quê?

<details><summary>Resposta</summary>

Com 9. O /21 é o prefixo original mais longo, e pelo LPM qualquer IP em 20.0.9.x deve seguir o /21. Se a entrada ficasse com 7, o resultado divergiria do gabarito.
</details>

**8.** Na rodada /16, quais filtros recebem uma chave constante?

<details><summary>Resposta</summary>

F3 (chave `0 0 16`) e F4 (chave `0 16`). Numa chave /16, `o3` e `o4` estão zerados, então essas chaves são iguais para qualquer IP.
</details>

**9.** Por que o gabarito é construído com os prefixos originais e não com as entradas expandidas?

<details><summary>Resposta</summary>

Para ser independente. Se ele usasse as entradas expandidas, um erro na expansão ou na regra de colisão estaria presente dos dois lados e a comparação daria "idêntico" mesmo com a resposta errada.
</details>

**10.** Se a taxa de falsos positivos dobrar, o que muda no resultado das consultas? E no tempo?

<details><summary>Resposta</summary>

No resultado, nada: todo "talvez" é conferido na tabela. No tempo, piora, porque haverá mais visitas inúteis à tabela, e cada uma é um acesso aleatório caro à memória.
</details>

**11.** São 1.000 consultas e blocos de 256 threads. Quantos blocos são lançados, e quantas threads saem sem fazer nada?

<details><summary>Resposta</summary>

`ceil(1000 / 256) = 4` blocos, ou 1.024 threads. As 24 últimas calculam um índice de 1.000 a 1.023, veem que `i >= n` e saem.
</details>

**12.** Por que não basta marcar o relógio da CPU antes e depois da chamada do kernel?

<details><summary>Resposta</summary>

Porque a chamada é assíncrona: ela volta assim que o pedido entra na fila da GPU, antes de o trabalho ser feito. O relógio mediria só o tempo de fazer o pedido. Usam-se eventos CUDA, que entram na mesma fila.
</details>

**13.** Num warp, 31 threads param em F1 na primeira rodada e 1 thread vai até a rodada /8. Quanto tempo o warp leva?

<details><summary>Resposta</summary>

O tempo da thread mais demorada. As outras 31 ficam ociosas esperando. Isso é o custo da divergência.
</details>

**14.** A v1 reescreve a consulta para a GPU?

<details><summary>Resposta</summary>

Não. O kernel chama a mesma `ipbf_lookup` da versão serial, que é compilada para CPU e GPU por causa de `__host__ __device__`. Só mudam os ponteiros dentro do `IpbfView`, que na GPU apontam para a memória do device.
</details>

**15.** Por que a comparação justa com a versão serial usa o tempo de ponta a ponta, e não só o do kernel?

<details><summary>Resposta</summary>

Porque na GPU os IPs precisam ser copiados para a placa e os resultados copiados de volta, e esse custo não existe na versão serial. Ignorá-lo faria a GPU parecer melhor do que ela é para quem usa o programa.
</details>

**16.** O kernel ficou mais rápido com filtros que erram 36% das vezes. Como isso é possível?

<details><summary>Resposta</summary>

Porque o custo que importa são as leituras fora da cache. Um falso positivo custa uma visita à tabela (cerca de 2 leituras). Um filtro preciso exige ler três filtros grandes, que não cabem na cache da placa. Com filtros minúsculos, as leituras de filtro ficam baratas, e a consulta faz menos leituras caras no total.
</details>

**17.** O tamanho do bloco não mudou o tempo do kernel. O que isso indica?

<details><summary>Resposta</summary>

Que a ocupação já era máxima com qualquer tamanho. O kernel usa poucos registradores, então a placa preenche todas as 2.048 vagas de thread de cada multiprocessador com blocos de 64 ou de 1.024.
</details>

**18.** Por que encolher a tabela inteira (E3b) diz mais sobre memória do que encolher só os filtros (E3)?

<details><summary>Resposta</summary>

Porque encolher só os filtros muda também a taxa de falsos positivos, e a tabela continua grande demais para a cache. Encolhendo tudo junto, sobra apenas o custo das contas, que pode então ser subtraído do tempo no tamanho real.
</details>

**19.** A compactação reduziu as etapas executadas pela metade e o tempo não caiu. O que isso diz sobre o gargalo?

<details><summary>Resposta</summary>

Que o gargalo não eram as etapas executadas (as contas), e sim as leituras de memória fora da cache. A compactação não muda o número de leituras: cada consulta continua lendo os mesmos filtros. A placa já estava perto do seu limite de leituras aleatórias por segundo.
</details>

**20.** Por que comparar o kernel com o SAXPY (92 GB/s) levou a uma conclusão errada?

<details><summary>Resposta</summary>

Porque o SAXPY lê a memória em sequência, e a consulta lê em posições sorteadas. O limite da placa para leituras aleatórias é muito menor. Comparado com o teto certo (0,9 bilhão de leituras por segundo), o kernel está a 82% a 93% do limite.
</details>

**21.** As versões v3a e v3b não aceleraram nada no tamanho real, mas com a tabela pequena foram até duas vezes mais rápidas. As otimizações estão certas ou erradas?

<details><summary>Resposta</summary>

Estão certas: elas tornam as contas mais baratas, e isso aparece quando as contas são o gargalo (tabela pequena, tudo na cache). No tamanho real o gargalo é a memória, e contas mais baratas só fazem as threads chegarem mais cedo à espera.
</details>

**22.** Por que usar pedaços pequenos na v5b piorou o tempo?

<details><summary>Resposta</summary>

Porque cada pedaço paga um custo fixo de chamada do kernel e de início das cópias. Com muitos pedaços pequenos esse custo se multiplica, e não há ganho de sobreposição que compense, já que as cópias com memória fixada são uma parte pequena do total.
</details>

**23.** No experimento sem filtros, as duas consultas executam exatamente o mesmo número de rodadas. Por quê?

<details><summary>Resposta</summary>

Porque nas duas versões uma rodada só é executada se nenhuma rodada anterior encontrou a chave na tabela. Os filtros nunca fazem uma rodada ser pulada: eles só evitam a visita à tabela dentro da rodada.
</details>

**24.** Sem filtros, a carga `synthetic` ficou quase duas vezes mais rápida na GPU e a `random` não mudou. O que explica a diferença?

<details><summary>Resposta</summary>

O número de leituras fora da cache. Na `synthetic` ele cai de 5,45 para 3,01 por consulta (as consultas acham a rota na segunda rodada, e os filtros custavam quatro leituras para evitar uma busca). Na `random` cai só de 5,55 para 4,66: há muitas rodadas sem rota, em que um "não" do F1 custa uma leitura e uma busca fracassada na tabela custa uma e meia.
</details>

**25.** Com a tabela pequena, a versão com filtros é 4 vezes mais rápida que a sem filtros. Isso contradiz o resultado no tamanho real?

<details><summary>Resposta</summary>

Não: é o cruzamento. Quando o filtro cabe na cache, perguntar a ele é quase de graça e um "não" encerra a rodada. Quando não cabe, cada pergunta ao filtro é uma leitura cara, igual à da tabela. O filtro de Bloom vale a pena enquanto cabe na cache.
</details>
