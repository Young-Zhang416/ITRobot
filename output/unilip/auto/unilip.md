# UNILIP: ADAPTING CLIP FOR UNIFIED MULTIMODAL UNDERSTANDING, GENERATION AND EDITING

Hao Tang1,2, Chenwei $\mathbf { X i e } ^ { 2 }$ , Xiaoyi $\mathbf { B a o ^ { 2 , 3 } }$ , Tingyu Weng2, Pandeng $\mathbf { L i } ^ { 2 }$ , Yun Zheng2, Liwei Wang1 1Center for Data Science, Peking University 2Alibaba Group 3CASIA

# ABSTRACT

In this paper, we propose UniLIP, a unified framework that adapts CLIP for multimodal understanding, generation and editing. Although CLIP excels at understanding, it lacks reconstruction abilities required to be a unified visual encoder. However, previous CLIP-based unified methods fail to balance understanding and reconstruction, leading to semantic degradation or inconsistent reconstructions. In contrast, we introduce a novel two-stage training scheme with a self-distillation strategy that progressively endows CLIP with high-fidelity reconstruction abilities while preserving its original comprehension performance. For enhanced reasoning and consistency in generation and editing, we further develop a dual-condition architecture built upon the MetaQuery framework. Our architecture jointly utilizes multimodal hidden states for rich contextual details and learnable query embeddings to harness the powerful reasoning abilities of Multimodal Large Language Models (MLLMs). Leveraging advanced image representation and architectural design, UniLIP demonstrates superior instruction following and edit fidelity. With only 1B and 3B parameters, UniLIP can outperform larger unified models such as BAGEL (7B) and Uniworld-V1 (12B), achieving state-of-the-art performance of 0.90 on GenEval, 0.63 on WISE, and 3.94 on ImgEdit. These results demonstrate that UniLIP successfully expands the application of CLIP, establishing its continuous features to not only serve as the optimal choice for understanding tasks but also achieve highly competitive performance in generation and editing tasks. Code and models are available at https://github.com/nnnth/UniLIP.

# 1 INTRODUCTION

The success of Large language models (LLMs) has driven unified modeling into multimodal domains, particularly in image understanding and generation. However, traditional approaches for these two tasks differ significantly: image understanding models align CLIP-like (Radford et al., 2021) semantic encoders with LLMs (Bai et al., 2025; Zhu et al., 2025), while image generation models either employ diffusion to model VAE latents (Xie et al., 2024a; Esser et al., 2024) or apply autoregressive modeling on discrete tokens encoded by VQVAE (Van Den Oord et al., 2017; Sun et al., 2024a). This divergence has sparked significant interest in a more unified approach.

Early efforts (Team, 2024; Zhou et al., 2024) combine VQVAE or VAE with LLMs for unification, but often achieve subpar performance in understanding because the encoder struggles to capture rich semantics. To mitigate this, recent works build unified tokenizers based on CLIP (Wu et al., 2024; Sun et al., 2024b; Qu et al., 2024; Han et al., 2025). While CLIP features possess rich semantics, they lack pixel details, requiring extra modifications for reconstruction. As depicted in Figure 1 (a), VILA-U et al. (Wu et al., 2024; Qu et al., 2024) discretize CLIP features, at the cost of information loss and worse understanding than the original CLIP. Emu2 (Sun et al., 2024b) freezes CLIP and finetunes a diffusion decoder to reconstruct images from CLIP features. However, as CLIP features lose pixel details, the diffusion decoder cannot produce consistent outputs (example in Figure 1), hindering editing tasks. Therefore, these methods either compromise CLIP’s original understanding performance or achieve inconsistent reconstruction, leading to a trade-off in unification.

To build an optimal unified tokenizer based on CLIP, we identify two key challenges: (1) How to adapt CLIP for reconstruction without compromising its original comprehension capabilities?

![](images/e964579c58a55f2643e28d60cb1504657c94ad4224bced451beb8d58d38b3381.jpg)  
Figure 1: CLIP-based reconstruction methods. (a) Quantizing CLIP features into discrete tokens. (b) Using CLIP features as the condition for the diffusion transformer. (c) Ours: Training CLIP for reconstruction with self-distillation constraints. The right part shows a comparison of reconstruction results. The diffusion decoder produces incorrect hole positions and counts, while quantizationbased methods exhibit distortions around the holes. In contrast, UniLIP achieves the best quality.

Training CLIP solely for reconstruction will lead to catastrophic forgetting in comprehension. (2) How to effectively utilize CLIP in generation and editing? While BLIP3-o (Chen et al., 2025a) validates CLIP is a better generation representation than VAE, it follows the reconstruction method of Emu2 (Sun et al., 2024b), requiring an extra diffusion process to decode CLIP features into images. This design not only adds computational costs but also hinders editing that demands consistency. UniWorld-V1 (Lin et al., 2025a) supports editing by conditioning on SigLIP (Zhai et al., 2023) features, but is limited to high-resolution images and depends on VAE features for generation, which are misaligned with the SigLIP features. Therefore, a more effective approach is required to enhance CLIP’s reconstruction and establish it as a bridge between understanding and generation tasks.

In this paper, we propose UniLIP, adapting CLIP for reconstruction, generation and editing without losing original understanding capabilities. For reconstruction, we propose a two-stage training approach: the first stage trains only the pixel decoder to align with the frozen CLIP, and the second stage enables CLIP for training. To further restrict feature distribution changes, as shown in Figure 1 (c), we adopt a self-distillation loss in the second stage, using the frozen CLIP as the teacher. To enable generation with UniLIP features, we follow the architecture of MetaQuery (Pan et al., 2025). However, this approach is ineffective for editing since fixed-length queries fail to capture rich information in visual features, leading to inconsistencies. Therefore, we propose a dual-condition architecture: both the multimodal hidden states of the MLLM and the query embedding are used as conditions for diffusion. This approach not only fully utilizes the information in UniLIP features, but also leverages the reasoning capabilities of the MLLM through the query embedding.

We implement UniLIP based on InternViT from InternVL3 (Zhu et al., 2025). After our two-stage training, UniLIP achieves the best reconstruction performance among CLIP-based methods while preserving understanding performance. Surprisingly, UniLIP also achieves improvements on several comprehension benchmarks (see Table 1), likely because reconstruction training allows UniLIP to capture more image details (see Figure 2). For generation and editing, we train with 40M public images. As our unified representations are well-aligned with text and reconstructable, UniLIP can achieve superior prompt alignment and edit consistency. In image generation, UniLIP outperforms all similarly-sized unified models on the GenEval and WISE benchmarks, scoring 0.90 and 0.63 respectively. In image editing, UniLIP obtains a score of 3.94 on ImgEdit, significantly surpassing larger models like UniWorld-V1 (Lin et al., 2025a) and BAGEL (Deng et al., 2025).

In summary, our main contributions are listed as follows:

(1) We propose UniLIP, which inherits CLIP’s state-of-the-art understanding capabilities and extends its application to generative tasks, achieving strong performance on multiple benchmarks.

(2) We introduce a novel training approach that extends CLIP for image reconstruction, overcoming its deficiency in capturing pixel details while preserving its original comprehension abilities.

(3) We propose a dual-condition architecture to bridge MLLM and the diffusion transformer, which effectively avoids information loss and maximizes UniLIP’s potential in editing tasks.

<table><tr><td rowspan="2">Model</td><td colspan="3">Reconstruction</td><td colspan="5">Understanding</td></tr><tr><td>rFID↓</td><td>PSNR↑</td><td>SSIM↑</td><td>MME-P个</td><td>MMBench↑</td><td>MMVP↑</td><td>AI2D个</td><td>TextVQA↑</td></tr><tr><td>Frozen CLIP (Zhu et al., 2025)</td><td>6.14</td><td>16.26</td><td>0.572</td><td>1492</td><td>72.6</td><td>67.3</td><td>69.4</td><td>74.1</td></tr><tr><td>UniLIP</td><td>0.31</td><td>24.62</td><td>0.788</td><td>1499</td><td>72.6</td><td>68.7</td><td>70.7</td><td>74.7</td></tr></table>

Table 1: Reconstruction and understanding performance comparisons. “Frozen CLIP” refers to the InternViT, and we train a pixel decoder to reconstruct images from its features.

Are there only two cakes in this image?

![](images/b0fd47a0ca34e046f797be66abd9fe9e8d6f5b59d0664bb126b0715b090aae8f.jpg)  
Which label represents Crust?   
Figure 2: Qualitative comparison of reconstruction and understanding results. In the first example, the reconstructed image from frozen CLIP only shows two cakes, and the cake on the left edge is indistinguishable. In the second example, the letters are not visible for frozen CLIP. This lack of detail results in misunderstanding, while UniLIP can capture them and answer correctly.

# 2 RELATED WORK

MLLMs for Image Understanding. Initial approaches (Liu et al., 2023; Zhu et al., 2023; Dai et al., 2023) align the features of visual encoders to LLM input spaces, achieving strong performance through instruction tuning. In this architecture, the visual encoder is crucial for perception, and CLIP (Radford et al., 2021) has become the optimal choice due to its robust alignment with text. Subsequent methods have explored the use of better CLIP, including SigLIP (Zhai et al., 2023) and InternViT (Chen et al., 2024d), enhancing performance through improved designs (Shi et al., $2 0 2 4 \mathrm { a }$ ; Tong et al., 2024a), larger model sizes (Liu et al., 2024a), better training strategies (Deitke et al., 2024), and extension to fine-grained perception tasks (Wang et al., 2024b; Tang et al., 2025). Nevertheless, these models remain specialized in comprehension without generative capabilities.

Unified MultiModal Understanding and Generation. Early efforts (Team, 2024; Zhou et al., 2024) typically share model weights and employ autoregressive modeling based on VQ-VAE or diffusion modeling utilizing VAE. However, these approaches often struggle to resolve task conflicts and suffer from shallow semantics. Subsequent works generally follow three main directions: First, decoupling the image encoder (Chen et al., 2025c) or introducing mixture-of-experts (MoE) (Shi et al., 2024b; Deng et al., 2025; Li et al., 2025; Liao et al., 2025) helps reduce task conflicts and improve model performance, but this benefit comes at the cost of increased complexity. Second, quantizing CLIP features (Wu et al., 2024; Qu et al., 2024; Huang et al., 2025; Ma et al., 2025) can boost understanding, though still lag behind with continuous CLIP-based models. Third, an increasingly popular strategy combines frozen MLLM with DiT (Tong et al., 2024b; Pan et al., 2025; Lin et al., 2025a; Wu et al., 2025b). Recently, BLIP3-o (Chen et al., 2025a) utilizes a DiT to generate CLIP features, achieving better prompt alignment than VAE-based approaches. Nonetheless, BLIP3-o faces two issues: (1) Following the reconstruction paradigm of Emu2 (Sun et al., 2024b), it fails to guarantee consistent reconstruction and editing. (2) Image generation requires two diffusion processes, first for CLIP features and then for VAE features. In contrast, UniLIP explicitly supplements the image details missing in CLIP features, enabling excellent reconstruction, generation, and editing performance through a lightweight pixel decoder and a single diffusion process.

Instruction-Guided Image Editing. Early methods (Brooks et al., 2023; Zhang et al., 2023) employ modular pipelines, using MLLMs to generate prompts or spatial cues that guide editing. To enhance semantic control, a significant trend is to explore direct latent-level fusion between MLLMs and diffusion decoders. Many approaches (Liu et al., 2025; Wu et al., 2025a) utilize MLLMs to extract rich semantic embeddings from both image and text, thereby conditioning the generative backbone for more faithful and controllable edits. However, since CLIP in MLLMs cannot capture pixel details, these methods still require a VAE for supplementary. UniWorld-V1 (Lin et al., 2025a)

finds that SigLIP can preserve consistency at high resolution, but still relies on VAE features for generation. In contrast, UniLIP can achieve consistent editing by adapting CLIP for reconstruction, maintaining coherence without resolution constraints and VAE dependence.

# 3 METHOD

![](images/3682fbb5cb57bb76d26e72f6cd98bd8fb8c89563201dbbf3ffb577cf97346292.jpg)  
Figure 3: Reconstruction training of UniLIP. Stage 1 trains the pixel decoder to learn reconstruction based on frozen CLIP features, only producing blurry reconstruction results. Stage 2 enables CLIP training while incorporating self-distillation supervision to maintain the original capability. The projection between CLIP and the pixel decoder is omitted for simplicity.

# 3.1 FINETUNING CLIP FOR IMAGE RECONSTRUCTION

Image reconstruction demands fine-grained details, whereas CLIP primarily encodes high-level semantics. Therefore, the central challenge is to inject details without eroding original semantics. In pilot experiments, we reconstruct images directly from frozen CLIP features. The output is noticeably blurry (Figure 3, Stage 1), yet revealing that CLIP still retains very weak pixel-level cues. Guided by this insight, we design a two-stage training scheme to locate and then amplify CLIP’s latent reconstruction capacity. During the second stage, we introduce a self-distillation loss to constrain distributional drift, thereby boosting reconstruction without impairing the original capacity.

Architecture. As illustrated in Figure 3, we employ an autoencoder architecture by pairing CLIP with a pixel decoder $D _ { \mathrm { p i x } }$ , using a projection $h _ { \phi }$ to align feature dimensions. The reconstruction process is:

$$
\hat { I } = D _ { \mathrm { p i x } } ( h _ { \phi } ( { \bf C L I P } ( I ) ) )
$$

Specifically, the input image $\mathbb { R } ^ { \frac { H } { p } \times \frac { W } { p } \times d }$ , where $p$ is the downsample ratio and $I ~ \in ~ \mathbb { R } ^ { H \times W \times 3 }$ is processed by CLIP to extract features $d$ is the feature dimension of CLIP. Then $h _ { \phi }$ $F _ { \mathrm { c l i p } } \in$ aligns the features to the input dimension of $D _ { \mathrm { p i x } }$ , obtaining $F _ { \mathrm { p r o j } } \in \mathbb { R } ^ { \frac { H } { p } \times \frac { W } { p } \times \hat { d } }$ . Finally, the pixel decoder $D _ { \mathrm { p i x } }$ reconstructs $\hat { I }$ from $F _ { \mathrm { p r o j } }$ . In practice, $h _ { \phi }$ is implemented using several MLPs.

Stage 1: Aligning the Pixel Decoder with CLIP. In this stage, we fix the CLIP and train the pixel decoder $D _ { \mathrm { p i x } }$ along with the projection $h _ { \phi }$ . This configuration allows the model to fully leverage the information embedded within CLIP features while preventing unnecessary alterations. To accelerate the convergence of training, the pixel decoder is initialized with pre-trained weights, while the projection is randomly initialized. The training objective is defined as:

$$
\mathcal { L } _ { \mathrm { s t a g e 1 } } = \mathcal { L } _ { \mathrm { M S E } } + \mathcal { L } _ { \mathrm { L P I P S } }
$$

where $\mathcal { L } _ { \mathrm { M S E } }$ represents pixel-wise reconstruction loss, and $\mathcal { L } _ { \mathrm { L P I P S } }$ represents the perceptual loss computed using the LPIPS metric (Zhang et al., 2018).

Stage 2: Refining CLIP with Self-Distillation. Since CLIP features inherently lack fine-grained pixel details, the reconstruction quality achieved in the first stage is unsatisfactory. Therefore, in the second stage, we allow CLIP to undergo training. To prevent the features from rapidly diverging

![](images/c314d4108a65940d5af68fb0edbb8e3b34170df075ccff4f319729020073e809.jpg)  
Figure 4: Overview of the dual-condition architecture in editing tasks. We replace InternViT with our UniLIP and freeze LLM to keep the original understanding performance. When generating images, UniLIP concatenates the multimodal hidden states and query embeddings as the input to the connector, which then serves as the condition for the diffusion transformer. This architecture effectively avoids information loss while leveraging the reasoning capabilities of LLMs through query embeddings. For generation tasks, simply remove the input of the reference image.

from their original distribution, we employ a self-distillation approach to constrain feature alterations. The training objective in this stage is:

$$
{ \mathcal { L } } _ { \mathrm { s t a g e 2 } } = { \mathcal { L } } _ { \mathrm { M S E } } + { \mathcal { L } } _ { \mathrm { L P I P S } } + \lambda \| F _ { \mathrm { o r i g } } - F _ { \mathrm { f t } } \| _ { 2 } ^ { 2 }
$$

where $\lambda$ is the weight for the distillation loss, $F _ { \mathrm { o r i g } }$ denotes the original CLIP features, and $F _ { \mathrm { f t } }$ is the fine-tuned CLIP features. We empirically find that setting $\lambda$ to 1 is sufficient (see Table 11).

Through our reconstruction training, we obtain a stronger UniLIP that not only supports reconstruction but also retains its original understanding performance, even achieving higher scores on several benchmarks (see Table 1). These results indicate that we have partially overcome CLIP’s prior shortcomings in capturing image details. UniLIP is also well-suited to generation and editing: (1) UniLIP can achieve a $3 2 \times$ compression ratio relative to the original image while remaining directly decodable into pixels by a lightweight decoder. (2) UniLIP exhibits strong alignment with text, leading to better prompt consistency in generation and a clearer correspondence between textual instructions and visual inputs during editing; (3) UniLIP can encode both pixel-level details and high-level semantics, thereby supplying all the information of the reference image for reliable editing.

# 3.2 DUAL CONDITIONS FOR IMAGE GENERATION AND EDITING

As UniLIP produces continuous features, we follow methods like MetaQuery (Pan et al., 2025) and BLIP3-o (Chen et al., 2025a) to build the generation pipeline. These methods employ query embeddings to bridge a frozen MLLM with a diffusion transformer, where the query tokens serve as the conditions for the generation process. Notably, in knowledge-augmented generation, query embeddings encode the MLLM’s reasoning result to implicitly define the target image content, resulting in better prompt alignment. However, such methods are rarely applied to editing tasks and have not demonstrated satisfactory quality or robust quantitative metrics in editing benchmarks.

We identify the main bottleneck as the fixed number of query embeddings. For example, BLIP3-o uses 64 tokens and MetaQuery uses 256 tokens, which limit the expressive capacity of the queries. This problem is not obvious in text-to-image generation, since most text prompts in generation benchmarks are short and LLMs excel at compressing text information. However, in editing, query embeddings need to retain the details of one or more reference images. Therefore, using a fixed number of tokens is inevitable for information loss, which leads to inconsistency in the editing.

To address this information bottleneck, we propose a dual-condition architecture to connect the MLLM and the diffusion transformer. As shown in Figure 4, in addition to the query embeddings, the multimodal hidden states of the MLLM are also used as conditions, forming dual conditions for cross attention in DiT. This supplements the information that cannot be captured by the query embeddings alone, such as pixel details from the reference images.

Table 2: CLIP-based reconstruction performance.   

<table><tr><td>Model</td><td>Res.</td><td>ratio</td><td>rFID↓</td><td>PSNR↑</td><td>SSIM↑</td></tr><tr><td>VILA-U (Wu et al.,2024)</td><td>256</td><td>16</td><td>1.80</td><td>-</td><td>-</td></tr><tr><td>Tokenflow (Qu et al., 2024)</td><td>256</td><td>16</td><td>1.37</td><td>21.41</td><td>0.687</td></tr><tr><td>DualViTok (Huang et al., 2025)</td><td>256</td><td>16</td><td>1.37</td><td>22.53</td><td>0.741</td></tr><tr><td>UniLIP</td><td>256</td><td>32</td><td>0.79</td><td>22.99</td><td>0.747</td></tr><tr><td>Emu2 (Sun et al., 2024b)</td><td>448</td><td>14</td><td>3.27</td><td>13.49</td><td>0.423</td></tr><tr><td> UniLIP</td><td>448</td><td>32</td><td>0.31</td><td>24.62</td><td>0.788</td></tr></table>

Table 3: Comparison with state-of-the-arts on visual understanding benchmarks.   

<table><tr><td>Model</td><td>#LLMParams</td><td>MME-P</td><td>MMB</td><td>MMMU</td><td>MM-Vet</td><td>SEED</td><td>AI2D</td><td>MMVP</td></tr><tr><td>Und. Only</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>LLaVA-OV(Li et al.,2024a)</td><td>1B</td><td>1238</td><td>52.1</td><td>31.4</td><td>29.1</td><td>65.5</td><td>57.1</td><td>-</td></tr><tr><td>InternVL2.5 (Chen et al.,2024c)</td><td>1B</td><td>=</td><td>70.7</td><td>41.2</td><td>48.8</td><td>-</td><td>69.3</td><td>31.3</td></tr><tr><td>InternVL3 (Zhu et al.,2025)</td><td>1B</td><td>1492</td><td>72.6</td><td>43.4</td><td>59.5</td><td>71.1</td><td>69.4</td><td>67.3</td></tr><tr><td>InternVL2.5 (Chen et al.,2024c)</td><td>1.8B</td><td>=</td><td>74.7</td><td>43.6</td><td>60.8</td><td>=</td><td>74.9</td><td>=</td></tr><tr><td>InternVL3 (Zhu et al.,2025)</td><td>1.8B</td><td>1633</td><td>80.6</td><td>48.2</td><td>62.2</td><td>75.0</td><td>78.5</td><td>72.7</td></tr><tr><td>Qwen2.5-VL (Bai et al.,2025)</td><td>3B</td><td>-</td><td>79.1</td><td>53.1</td><td>61.8</td><td>-</td><td>81.6</td><td>1</td></tr><tr><td>Emu3-Chat (Wang et al.,2024c)</td><td>8B</td><td>1244</td><td>58.5</td><td>31.6</td><td>37.2</td><td>68.2</td><td>70.0</td><td>36.6</td></tr><tr><td>Und. and Gen.</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Chameleon (Team,2024)</td><td>7B</td><td>-</td><td>35.7</td><td>28.4</td><td>8.3</td><td>=</td><td></td><td>0.0</td></tr><tr><td>VILA-U (Wu et al.,2024)</td><td>7B</td><td>1336</td><td>66.6</td><td>32.2</td><td>27.7</td><td>56.3</td><td>=</td><td>22.0</td></tr><tr><td>MetaMorph (Tong et al.,2024b)</td><td>8B</td><td>1</td><td>75.2</td><td>41.8</td><td>1</td><td>-</td><td>=</td><td>48.3</td></tr><tr><td>SEED-X(Ge et al.,2024)</td><td>13B</td><td>1457</td><td>70.1</td><td>35.6</td><td>43.0</td><td>66.5</td><td>=</td><td>-</td></tr><tr><td>TokenFlow-B (Qu et al., 2024)</td><td>13B</td><td>1354</td><td>55.3</td><td>34.2</td><td>22.4</td><td>60.4</td><td>54.2</td><td>-</td></tr><tr><td>Show-O (Xie et al.,2024b)</td><td>1.3B</td><td>1097</td><td></td><td>26.7</td><td></td><td>-</td><td></td><td>=</td></tr><tr><td>ILLUME (Wang et al.,2024a)</td><td>7B</td><td>1445</td><td>75.1</td><td>38.2</td><td>37.0</td><td>-</td><td>71.4</td><td></td></tr><tr><td>Janus-Pro (Chen et al.,2025c)</td><td>7B</td><td>1567</td><td>79.2</td><td>41.0</td><td>50.0</td><td>72.1</td><td>-</td><td></td></tr><tr><td>Harmon (Wu et al.,2025c)</td><td>1.5B</td><td>1155</td><td>65.5</td><td>38.9</td><td>-</td><td>67.1</td><td>-</td><td></td></tr><tr><td>MetaQuery-B (Pan et al.,2025)</td><td>1B</td><td>1238</td><td>58.5</td><td>31.4</td><td>29.1</td><td>66.6</td><td>=</td><td></td></tr><tr><td>BAGEL (Deng et al.,2025)</td><td>3B</td><td>1610</td><td>79.2</td><td>43.2</td><td>48.2</td><td></td><td></td><td>54.7</td></tr><tr><td>BLIP3-o (Chen et al.,2025a)</td><td>4B</td><td>1528</td><td>78.6</td><td>46.6</td><td>60.1</td><td>73.8</td><td></td><td>-</td></tr><tr><td>TokLIP (Lin et al.,2025b)</td><td>7B</td><td>1410</td><td>-</td><td>42.1</td><td>-</td><td>65.2</td><td></td><td>=</td></tr><tr><td>Tar (Han et al., 2025)</td><td>7B</td><td>1571</td><td>74.4</td><td>39.0</td><td></td><td>73.0</td><td></td><td></td></tr><tr><td>UniLIP-1B</td><td>1B</td><td>1499</td><td>72.6</td><td>43.3</td><td>59.4</td><td>71.0</td><td>70.7</td><td>68.7</td></tr><tr><td>UniLIP-3B</td><td>2B</td><td>1636</td><td>80.7</td><td>48.7</td><td>62.2</td><td>75.0</td><td>78.6</td><td>73.0</td></tr></table>

Our architecture successfully decouples generation and editing into complementary subtasks: the MLLM extracts rich contextual information and performs reasoning to determine the outcome, while the DiT synthesizes the image conditioned on the extracted and inferred cues. Critically, the proposed dual-condition framework guarantees lossless information propagation during this decoupling, thereby allowing UniLIP to fully exploit its advantages in both generation and editing.

# 4 EXPERIMENTS

# 4.1 IMPLEMENTATION DETAILS

Architectures. We introduce two model variants, UniLIP-1B and UniLIP-3B, which are constructed by integrating the InternVL3 (Zhu et al., 2025) with the SANA (Xie et al., 2024a). Specifically, UniLIP-1B combines InternVL3-1B with SANA-0.6B, whereas UniLIP-3B utilizes InternVL3-2B and SANA-1.6B. We directly employ the InternViT from InternVL3 as the CLIP and adopt the pixel decoder from DC-AE (Chen et al., 2024b). Our connector consists of 6 layers, maintaining the same structure and dimensions as the LLM in InternVL3. For the learnable queries, we set $N { = } 2 5 6$ .

Training Data. We use the image generation data from BLIP3-o (Chen et al., 2025a). The pretraining data includes 27M samples recaptioned by Qwen2.5-VL-7B (Bai et al., 2025), 5M samples from CC12M (Changpinyo et al., 2021) and 4M synthesized images from JourneyDB (Sun et al., 2023). The instruction tuning data consists of 60K high-quality image-text pairs, generated by GPT4o (OpenAI, 2025). For editing, we use data from GPT-Image-Edit-1.5M (Wang et al., 2025) for pretraining. In instruction tuning, we use ShareGPT-4o-Image (Chen et al., 2025b), which contains 46K editing samples. Since we freeze the LLM, understanding data is not required.

Table 4: Evaluation of text-to-image generation ability on GenEval and WISE benchmark.   

<table><tr><td rowspan="2">Model</td><td rowspan="2">#Params</td><td colspan="2">GenEval</td><td colspan="2"></td><td rowspan="2">WISE Biology</td><td rowspan="2">Overall</td></tr><tr><td>Counting</td><td>Position</td><td>Overall</td><td>Cultural</td></tr><tr><td>Gen. Only</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SDXL (Podell et al., 2023)</td><td>2.6B</td><td>0.39</td><td>0.15</td><td>0.55</td><td>0.43</td><td>0.44</td><td>0.43</td></tr><tr><td>FLUX.1-dev (Labs,2023)</td><td>12B</td><td>0.75</td><td>0.68</td><td>0.82</td><td>0.48</td><td>0.42</td><td>0.50</td></tr><tr><td>PixArt-α (Chen et al.,2024a)</td><td>0.6B</td><td>0.44</td><td>0.08</td><td>0.48</td><td>0.45</td><td>0.49</td><td>0.47</td></tr><tr><td>Emu3-Gen (Wang et al.,2024c)</td><td>8B</td><td>0.34</td><td>0.17</td><td>0.54</td><td>0.34</td><td>0.41</td><td>0.39</td></tr><tr><td>SD3-Medium (Esser et al.,2024)</td><td>2B</td><td>0.72</td><td>0.33</td><td>0.74</td><td>0.42</td><td>0.39</td><td>0.42</td></tr><tr><td>Sana-1.6B (Xie et al.,2024a)</td><td>1.6B</td><td>0.62</td><td>0.21</td><td>0.66</td><td>-</td><td>-</td><td></td></tr><tr><td colspan="8">Und. and Gen.</td></tr><tr><td>VILA-U (Wu et al.,2024)</td><td>7B</td><td></td><td></td><td>=</td><td>0.26</td><td>0.35</td><td>0.31</td></tr><tr><td>TokenFlow-XL (Qu et al.,2024)</td><td>14B</td><td>0.41</td><td>0.16</td><td>0.55</td><td>1</td><td>-</td><td>-</td></tr><tr><td>ILLUME+ (Huang et al., 2025)</td><td>3B+2.6B</td><td>0.62</td><td>0.42</td><td>0.72</td><td>1</td><td>=</td><td>1</td></tr><tr><td>Janus-Pro (Chen et al.,2025c)</td><td>7B</td><td>0.59</td><td>0.79</td><td>0.80</td><td>0.30</td><td>0.36</td><td>0.35</td></tr><tr><td>MetaQuery-B (Pan et al.,2025)</td><td>1B + 1.6B</td><td>1</td><td>1</td><td>0.74</td><td>0.44</td><td>0.41</td><td>0.46</td></tr><tr><td>MetaQuery-XL (Pan et al.,2025)</td><td>7B + 1.6B</td><td>■</td><td>=</td><td>0.80</td><td>0.56</td><td>0.49</td><td>0.55</td></tr><tr><td>Harmon (Wu et al.,2025c)</td><td>1.5B + 1B</td><td>0.66</td><td>0.74</td><td>0.76</td><td>0.38</td><td>0.37</td><td>0.41</td></tr><tr><td>BLIP3-o-4B (Chen et al., 2025a)</td><td>3B +1.4B</td><td>-</td><td>■</td><td>0.81</td><td>-</td><td>-</td><td>0.50</td></tr><tr><td>BLIP3-o-8B (Chen et al.,2025a)</td><td>7B+1.4B</td><td>■</td><td>=</td><td>0.84</td><td>■</td><td>=</td><td>0.62</td></tr><tr><td>BAGEL (Deng et al.,2025)</td><td>7B+7B</td><td>0.81</td><td>0.64</td><td>0.82</td><td>0.44</td><td>0.44</td><td>0.52</td></tr><tr><td>OpenUni-B(Wu et al.,2025b)</td><td>1B+0.6B</td><td>0.74</td><td>0.77</td><td>0.84</td><td>0.37</td><td>0.39</td><td>0.43</td></tr><tr><td>OpenUni-L (Wu et al.,2025b)</td><td>2B + 1.6B</td><td>0.77</td><td>0.75</td><td>0.85</td><td>0.51</td><td>0.48</td><td>0.52</td></tr><tr><td>Show-o2 (Xie et al.,2025)</td><td>7B</td><td>0.58</td><td>0.52</td><td>0.76</td><td>0.33</td><td>0.39</td><td>0.39</td></tr><tr><td>Tar (Han et al.,2025)</td><td>7B</td><td>0.83</td><td>0.80</td><td>0.84</td><td>-</td><td>-</td><td>-</td></tr><tr><td>UniLIP-1B</td><td>1B + 0.6B</td><td>0.83</td><td>0.83</td><td>0.88</td><td>0.54</td><td>0.50</td><td>0.56</td></tr><tr><td>UniLIP-3B</td><td>2B + 1.6B</td><td>0.84</td><td>0.86</td><td>0.90</td><td>0.66</td><td>0.60</td><td>0.63</td></tr></table>

<table><tr><td>Model</td><td># Params</td><td>Add</td><td>Adjust</td><td>Replace</td><td>Remove</td><td>Bkg.</td><td>Style</td><td>Overall</td></tr><tr><td>GPT-4o (OpenAI, 2025)</td><td>1</td><td>4.61</td><td>4.33</td><td>4.35</td><td>3.66</td><td>4.57</td><td>4.93</td><td>4.20</td></tr><tr><td>MagicBrush (Zhang et al.,2023)</td><td>0.9B</td><td>2.84</td><td>1.58</td><td>1.97</td><td>1.58</td><td>1.75</td><td>2.38</td><td>1.90</td></tr><tr><td>Instruct-P2P (Brooks et al.,2023)</td><td>0.9B</td><td>2.45</td><td>1.83</td><td>2.01</td><td>1.50</td><td>1.44</td><td>3.55</td><td>1.88</td></tr><tr><td>AnyEdit (Yu et al.,2025)</td><td>1.3B</td><td>3.18</td><td>2.95</td><td>2.47</td><td>2.23</td><td>2.24</td><td>2.85</td><td>2.45</td></tr><tr><td>UltraEdit (Zhao et al.,2024)</td><td>2.0B</td><td>3.44</td><td>2.81</td><td>2.96</td><td>1.45</td><td>2.83</td><td>3.76</td><td>2.70</td></tr><tr><td>OmniGen (Xiao et al.,2025)</td><td>3.8B</td><td>3.47</td><td>3.04</td><td>2.94</td><td>2.43</td><td>3.21</td><td>4.19</td><td>2.96</td></tr><tr><td>Step1X-Edit (Liu et al., 2025)</td><td>7B+12B</td><td>3.88</td><td>3.14</td><td>3.40</td><td>2.41</td><td>3.16</td><td>4.63</td><td>3.06</td></tr><tr><td>ICEdit (Zhang et al.,2025)</td><td>12B</td><td>3.58</td><td>3.39</td><td>3.15</td><td>2.93</td><td>3.08</td><td>3.84</td><td>3.05</td></tr><tr><td>BAGEL (Deng et al., 2025)</td><td>7B+7B</td><td>3.56</td><td>3.31</td><td>3.30</td><td>2.62</td><td>3.24</td><td>4.49</td><td>3.20</td></tr><tr><td>UniWorld-V1 (Lin et al.,2025a)</td><td>7B+12B</td><td>3.82</td><td>3.64</td><td>3.47</td><td>3.24</td><td>2.99</td><td>4.21</td><td>3.26</td></tr><tr><td>Janus-4o (Chen et al.,2025b)</td><td>7B</td><td>3.60</td><td>3.25</td><td>3.27</td><td>2.28</td><td>3.32</td><td>4.47</td><td>3.26</td></tr><tr><td>OmniGen2 (Wu et al.,2025a)</td><td>3B+4B</td><td>3.57</td><td>3.06</td><td>3.74</td><td>3.20</td><td>3.57</td><td>4.81</td><td>3.44</td></tr><tr><td>UniLIP-1B</td><td>1B+0.6B</td><td>4.11</td><td>3.58</td><td>4.30</td><td>3.97</td><td>4.00</td><td>4.87</td><td>3.81</td></tr><tr><td>UniLIP-3B</td><td>2B+1.6B</td><td>4.29</td><td>3.90</td><td>4.44</td><td>4.10</td><td>4.14</td><td>4.80</td><td> 3.94</td></tr></table>

# Table 5: Evaluation of image editing ability on ImgEdit benchmark.

Image Reconstruction Training. We train on the BLIP3-o pretraining data using 4 A100 GPUs with a batch size of 64 and a learning rate of 1e-4. The first stage runs for $3 0 0 \mathrm { k }$ steps at $2 2 4 \times 2 2 4$ resolution. The second stage consists of 400k steps at $2 2 4 \times 2 2 4$ followed by 100k steps at $4 4 8 \times$ 448. We enable adversarial training (Karras et al., 2019) after $2 0 0 \mathrm { k }$ steps in the second stage. To further restrict parameter updates, the learning rate of CLIP is set to 1e-5 in the second stage.

Image Generation and Editing Training. We adopt a three-stage training approach. In the first stage, we freeze the MLLM and diffusion transformer, and train only the connector on generation data for 50k steps. In the second stage, we train both the connector and diffusion transformer on generation and editing data for 200k steps. In the third stage, we train on instruction-tuning data for both generation and editing tasks for $3 0 \mathrm { k }$ steps. All stages use a batch size of 512 with a cosine learning rate decay schedule ranging from 1e-4 to 1e-5.

# 4.2 COMPARISON WITH STATE-OF-THE-ARTS

Image Reconstruction. Table 2 compares the performance of CLIP-based tokenizers on the ImageNet $5 0 \mathrm { k }$ validation set. Since our 1B and 3B models employ vision encoders and pixel decoders with identical model size, their reconstruction performance is also nearly identical (see Appendix B.1). For brevity, we only report the results for UniLIP in 1B model. At a $2 5 6 \times 2 5 6$ resolution, UniLIP outperforms previous quantized CLIP tokenizers, achieving a 0.58 rFID improvement over DualViTok (Huang et al., 2025). Notably, UniLIP has a higher downsampling ratio, which enhances the efficiency of subsequent generation tasks. At $4 4 8 \times 4 4 8$ resolution, we benchmark against Emu2 (Sun et al., 2024b), which uses a diffusion decoder to reconstruct $1 0 2 4 \times 1 0 2 4$ images from $4 4 8 \times 4 4 8$ inputs. For a fair comparison, we resize Emu2’s outputs to $4 4 8 \times 4 4 8$ . Thanks to our dedicated reconstruction training, UniLIP significantly outperforms Emu2 with a 2.96 improvement in rFID and an 11.13 gain in PSNR. These results suggest that methods relying on diffusion decoders to supplement details often struggle to maintain fidelity to the original image. In contrast, our approach more effectively preserves and reconstructs pixel-level details from the CLIP features.

![](images/a2711e2f4539dd560df27a7b61ac00939c78936e107309cf776143685c0a0910.jpg)  
Figure 5: Qualitative results of image generation and editing.

Multimodal Understanding. We replace InternViT in InternVL3 with our UniLIP for evaluation. The benchmarks include MME-P (MME-Perception) (Fu et al., 2023), MMB (MMBench) (Liu et al., 2024c), MMMU (Yue et al., 2024), MM-Vet (Yu et al., 2023), SEED (SEED-Bench Img) (Li et al., 2024b), AI2D (Kembhavi et al., 2016), and MMVP (Tong et al., 2024c). As shown in Table 3, we compare UniLIP with both unified models and understanding-only models (indicated as Und. Only). Because our reconstruction training can effectively maintain the original capabilities, UniLIP can achieve state-of-the-art understanding performance compared to previous unified models with similar scales. It is noteworthy that UniLIP’s understanding performance significantly surpasses previous methods that quantize CLIP features, such as Tar (7B), VILA-U (7B), and TokenFlow (14B), even though our model size is much smaller.

Image Generation. We primarily evaluate the model’s image generation capabilities on two benchmarks: GenEval (Ghosh et al., 2023) and WISE (Niu et al., 2025). GenEval examines how well the attributes of generated objects can be controlled by user instructions, including counting, position, and color attributes. WISE tests whether the model can understand text prompts that contain complex semantics and world knowledge. Table 4 presents the performance on GenEval and WISE benchmarks. Benefiting from our rich semantic features, the generation results of UniLIP align more effectively with text prompts, earning a score of 0.90 on the GenEval benchmark and 0.63 on the WISE benchmark. This result not only significantly outperforms models of similar size, such as Harmon, Janus-Pro, and MetaQuery, but is also comparable to larger models like BLIP3-o and BAGEL, indicating that UniLIP is a better choice for building a unified model based on MLLMs. Qualitative results are presented in Figure 5 and Figure 8 (comparisons), which showcase UniLIP’s ability to generate aesthetically pleasing images that closely adhere to user prompts.

Table 6: Ablation of reconstruction training strategies on reconstruction and understanding performance. “Lr Decay” refers to setting the learning rate of CLIP to 1e-5.   

<table><tr><td rowspan="2">Two Stage</td><td rowspan="2">Self- Distillation</td><td rowspan="2">Lr Decay</td><td colspan="3">Reconstruction</td><td colspan="5">Understanding</td></tr><tr><td>rFID↓</td><td>PSNR↑</td><td>SSIM↑</td><td>MME-P↑</td><td>MMBench个</td><td>MMVP↑</td><td>AI2D个</td><td>TextVQA↑</td></tr><tr><td>X</td><td>X</td><td>×</td><td>0.43</td><td>26.01</td><td>0.819</td><td>124</td><td>0</td><td>47.3</td><td>27.9</td><td>0</td></tr><tr><td>√</td><td></td><td>√</td><td>0.29</td><td>25.28</td><td>0.804</td><td>709</td><td>18.4</td><td>50.0</td><td>50.0</td><td>7.5</td></tr><tr><td>√</td><td></td><td>×</td><td>0.28</td><td>25.11</td><td>0.801</td><td>1466</td><td>71.4</td><td>66.7</td><td>68.3</td><td>67.3</td></tr><tr><td>X</td><td></td><td>√</td><td>0.35</td><td>24.61</td><td>0.782</td><td>1478</td><td>72.0</td><td>67.3</td><td>69.5</td><td>74.0</td></tr><tr><td></td><td></td><td>√</td><td>0.31</td><td>24.62</td><td>0.788</td><td>1499</td><td>72.6</td><td>68.7</td><td>70.7</td><td>74.7</td></tr></table>

Table 7: Ablation of dual condition architecture on WISE and ImgEdit benchmark.   

<table><tr><td>Multimodal Hidden States</td><td>Query Embedding</td><td>WISE</td><td>ImgEdit</td></tr><tr><td>√</td><td></td><td>0.47</td><td>3.62</td></tr><tr><td>X</td><td>美</td><td>0.52</td><td>3.38</td></tr><tr><td></td><td></td><td>0.56</td><td>3.81</td></tr></table>

Table 8: Ablation of image tokenizers for reference (editing only) and target images in training.   

<table><tr><td>Reference</td><td>Target</td><td>GenEval</td><td>WISE</td><td>ImgEdit</td></tr><tr><td>CLIP</td><td>VAE</td><td>0.84</td><td>0.46</td><td>3.37</td></tr><tr><td>UniLIP</td><td>VAE</td><td>0.85</td><td>0.48</td><td>3.70</td></tr><tr><td>CLIP</td><td>UniLIP</td><td>0.88</td><td>0.53</td><td>3.42</td></tr><tr><td>UniLIP</td><td>UniLIP</td><td>0.88</td><td>0.56</td><td>3.81</td></tr></table>

Image Editing. We primarily evaluate image editing capabilities on ImgEdit-Bench (Ye et al., 2025). As shown in Table 5, we achieve a highly competitive performance, with an overall score of 3.94, surpassing OmniGen2 (3.44) and UniWorld-V1 (3.26). This strong performance stems from the advantages of UniLIP’s features, which are not only semantically rich and well-aligned with editing instructions but also retain fine-grained visual details. Our proposed dual-condition architecture is designed to fully leverage this rich information, enabling precise edits while preventing detail loss and maintaining consistency in unedited regions. The qualitative results in Figure 5 showcase UniLIP’s ability to accurately modify images while preserving the integrity of surrounding areas. Further visual comparisons are provided in the appendix in Figure 9.

# 4.3 ABLATION STUDY

Strategies in Reconstruction Training. We present an ablation of the core design choices in reconstruction training in Table 6. The first row shows the baseline where CLIP is directly finetuned with the reconstruction objective. Although this achieves the best reconstruction PSNR, the understanding performance drops significantly, with results on several benchmarks falling to zero. All three training strategies we adopt help preserve the understanding ability of the CLIP, with only a minor loss in reconstruction performance compared to the baseline. Among them, self-distillation training proves to be the most effective; removing it leads to a 54.2 point decrease in MMBench.

Dual-condition Architecture. Table 7 presents an ablation of the dual-condition architecture in UniLIP-1B. On the WISE benchmark, which requires knowledge-driven generation, query embeddings make better use of the MLLM’s reasoning ability and lead to a 5-point improvement compared to using only the multimodal hidden states. In editing, however, relying solely on query embeddings results in poor performance, achieving a score of only 3.38 on ImgEdit, which is lower than using just the multimodal hidden states. This is primarily because the query embeddings cannot effectively compress the information in the reference image, resulting in inconsistency. The dual condition architecture combines the advantages of both approaches, thereby achieving optimal performance.

Encoders for reference and target images. Table 8 presents an ablation on encoder choices for reference and target images in UniLIP-1B. The target image encoder cannot be a CLIP, because it either produces blurry reconstructions or requires an additional DiT to generate images. Replacing the reference image encoder with CLIP (original InternViT) significantly decreases editing performance (from 3.81 to 3.42), as CLIP lacks pixel details, leading to mismatches between generated and reference images (see Appendix Figure 10). Using VAE (DC-AE) as the target image encoder also reduces generation and editing quality, especially on WISE (from 0.56 to 0.48). These findings indicate that UniLIP achieves superior prompt alignment compared to VAE, which is consistent with the results in BLIP3-o (Chen et al., 2025a). Overall, UniLIP serves as a more capable unified encoder than CLIP and VAE, offering richer pixel detail and enhanced instruction adherence.

# 5 CONCLUSION

In this paper, we propose UniLIP, a general framework that extends CLIP to support understanding, reconstruction, generation, and editing simultaneously, paving the way for more powerful and unified multimodal models. By introducing a carefully designed two-stage training scheme with a self-distillation constraint, UniLIP effectively overcomes the conventional trade-off between semantic comprehension and pixel-level detail preservation. Furthermore, the dual-condition architecture seamlessly bridges MLLMs and generative diffusion models, enabling image synthesis and editing with superior detail and consistency. We demonstrate the superiority of UniLIP across a wide range of benchmarks, setting a new promising direction for unified multimodal foundation models.

# REPRODUCIBILITY STATEMENT

We have made every effort to ensure that the results presented in this paper are reproducible. The model configurations, datasets, hardware types, training and inference hyperparameters are described in detail in Section 4.1 and Appendix A. Moreover, the pre-trained models and datasets we utilized are all open-sourced and easily accessible.

# REFERENCES

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv:2502.13923, 2025.

James Betker, Gabriel Goh, Li Jing, Tim Brooks, Jianfeng Wang, Linjie Li, Long Ouyang, Juntang Zhuang, Joyce Lee, Yufei Guo, et al. Improving image generation with better captions. Computer Science, 2023.

Tim Brooks, Aleksander Holynski, and Alexei A Efros. Instructpix2pix: Learning to follow image editing instructions. In CVPR, 2023.

Soravit Changpinyo, Piyush Sharma, Nan Ding, and Radu Soricut. Conceptual $1 2 \mathrm { m }$ : Pushing webscale image-text pre-training to recognize long-tail visual concepts. In CVPR, 2021.

Jiuhai Chen, Zhiyang Xu, Xichen Pan, Yushi Hu, Can Qin, Tom Goldstein, Lifu Huang, Tianyi Zhou, Saining Xie, Silvio Savarese, et al. Blip3-o: A family of fully open unified multimodal models-architecture, training and dataset. arXiv:2505.09568, 2025a.

Junsong Chen, Chongjian Ge, Enze Xie, Yue Wu, Lewei Yao, Xiaozhe Ren, Zhongdao Wang, Ping Luo, Huchuan Lu, and Zhenguo Li. Pixart- $\cdot \sigma$ : Weak-to-strong training of diffusion transformer for 4k text-to-image generation. In ECCV, 2024a.

Junying Chen, Zhenyang Cai, Pengcheng Chen, Shunian Chen, Ke Ji, Xidong Wang, Yunjin Yang, and Benyou Wang. Sharegpt-4o-image: Aligning multimodal models with gpt-4o-level image generation. arXiv:2506.18095, 2025b.

Junyu Chen, Han Cai, Junsong Chen, Enze Xie, Shang Yang, Haotian Tang, Muyang Li, Yao Lu, and Song Han. Deep compression autoencoder for efficient high-resolution diffusion models. arXiv:2410.10733, 2024b.

Xiaokang Chen, Zhiyu Wu, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, and Chong Ruan. Janus-pro: Unified multimodal understanding and generation with data and model scaling. arXiv:2501.17811, 2025c.

Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, et al. Expanding performance boundaries of open-source multimodal models with model, data, and test-time scaling. arXiv:2412.05271, 2024c.

Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In CVPR, 2024d.

Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, and Steven Hoi. Instructblip: Towards general-purpose vision-language models with instruction tuning. In NeurIPS, 2023.

Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art multimodal models. arXiv:2409.17146, 2024.

Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou, Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiaonan Nie, Ziang Song, et al. Emerging properties in unified multimodal pretraining. arXiv:2505.14683, 2025.

Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Muller, Harry Saini, Yam ¨ Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In ICML, 2024.

Chaoyou Fu, Peixian Chen, Yunhang Shen, Yulei Qin, Mengdan Zhang, Xu Lin, Jinrui Yang, Xiawu Zheng, Ke Li, Xing Sun, et al. Mme: A comprehensive evaluation benchmark for multimodal large language models. arXiv:2306.13394, 2023.

Yuying Ge, Sijie Zhao, Jinguo Zhu, Yixiao Ge, Kun Yi, Lin Song, Chen Li, Xiaohan Ding, and Ying Shan. Seed-x: Multimodal models with unified multi-granularity comprehension and generation. arXiv:2404.14396, 2024.

Dhruba Ghosh, Hannaneh Hajishirzi, and Ludwig Schmidt. Geneval: An object-focused framework for evaluating text-to-image alignment. In NeurIPS, 2023.

Jiaming Han, Hao Chen, Yang Zhao, Hanyu Wang, Qi Zhao, Ziyan Yang, Hao He, Xiangyu Yue, and Lu Jiang. Vision as a dialect: Unifying visual understanding and generation via text-aligned representations. arXiv:2506.18898, 2025.

Runhui Huang, Chunwei Wang, Junwei Yang, Guansong Lu, Yunlong Yuan, Jianhua Han, Lu Hou, Wei Zhang, Lanqing Hong, Hengshuang Zhao, et al. Illume+: Illuminating unified mllm with dual visual tokenization and diffusion refinement. arXiv:2504.01934, 2025.

Tero Karras, Samuli Laine, and Timo Aila. A style-based generator architecture for generative adversarial networks. In CVPR, 2019.

Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In ECCV, 2016.

Dongwon Kim, Ju He, Qihang Yu, Chenglin Yang, Xiaohui Shen, Suha Kwak, and Liang-Chieh Chen. Democratizing text-to-image masked generative models with compact text-aware onedimensional tokens. arXiv preprint arXiv:2501.07730, 2025.

Black Forest Labs. Flux. https://github. com/black-forest-labs/flux, 2023.

Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. arXiv:2408.03326, 2024a.

Bohao Li, Yuying Ge, Yixiao Ge, Guangzhi Wang, Rui Wang, Ruimao Zhang, and Ying Shan. Seed-bench: Benchmarking multimodal large language models. In CVPR, 2024b.

Daiqing Li, Aleks Kamko, Ehsan Akhgari, Ali Sabet, Linmiao Xu, and Suhail Doshi. Playground v2. 5: Three insights towards enhancing aesthetic quality in text-to-image generation. arXiv:2402.17245, 2024c.

Hao Li, Changyao Tian, Jie Shao, Xizhou Zhu, Zhaokai Wang, Jinguo Zhu, Wenhan Dou, Xiaogang Wang, Hongsheng Li, Lewei Lu, et al. Synergen-vl: Towards synergistic image understanding and generation with vision experts and token folding. In CVPR, 2025.

Chao Liao, Liyang Liu, Xun Wang, Zhengxiong Luo, Xinyu Zhang, Wenliang Zhao, Jie Wu, Liang Li, Zhi Tian, and Weilin Huang. Mogao: An omni foundation model for interleaved multi-modal generation. arXiv:2505.05472, 2025.

Bin Lin, Zongjian Li, Xinhua Cheng, Yuwei Niu, Yang Ye, Xianyi He, Shenghai Yuan, Wangbo Yu, Shaodong Wang, Yunyang Ge, et al. Uniworld: High-resolution semantic encoders for unified visual understanding and generation. arXiv:2506.03147, 2025a.

Haokun Lin, Teng Wang, Yixiao Ge, Yuying Ge, Zhichao Lu, Ying Wei, Qingfu Zhang, Zhenan Sun, and Ying Shan. Toklip: Marry visual tokens to clip for multimodal comprehension and generation. arXiv:2505.05422, 2025b.

Dongyang Liu, Renrui Zhang, Longtian Qiu, Siyuan Huang, Weifeng Lin, Shitian Zhao, Shijie Geng, Ziyi Lin, Peng Jin, Kaipeng Zhang, et al. Sphinx-x: Scaling data and parameters for a family of multi-modal large language models. arXiv:2402.05935, 2024a.

Hao Liu, Wilson Yan, Matei Zaharia, and Pieter Abbeel. World model on million-length video and language with blockwise ringattention. arXiv:2402.08268, 2024b.

Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. In NeurIPS, 2023.

Shiyu Liu, Yucheng Han, Peng Xing, Fukun Yin, Rui Wang, Wei Cheng, Jiaqi Liao, Yingming Wang, Honghao Fu, Chunrui Han, et al. Step1x-edit: A practical framework for general image editing. arXiv:2504.17761, 2025.

Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, et al. Mmbench: Is your multi-modal model an all-around player? In ECCV, 2024c.

Chuofan Ma, Yi Jiang, Junfeng Wu, Jihan Yang, Xin Yu, Zehuan Yuan, Bingyue Peng, and Xiaojuan Qi. Unitok: A unified tokenizer for visual generation and understanding. arXiv:2502.20321, 2025.

Yuwei Niu, Munan Ning, Mengren Zheng, Weiyang Jin, Bin Lin, Peng Jin, Jiaqi Liao, Chaoran Feng, Kunpeng Ning, Bin Zhu, et al. Wise: A world knowledge-informed semantic evaluation for text-to-image generation. arXiv:2503.07265, 2025.

OpenAI. Introducing 4o image generation, 2025. URL https://openai.com/index/ introducing-4o-image-generation/.

Xichen Pan, Satya Narayan Shukla, Aashu Singh, Zhuokai Zhao, Shlok Kumar Mishra, Jialiang Wang, Zhiyang Xu, Jiuhai Chen, Kunpeng Li, Felix Juefei-Xu, et al. Transfer between modalities with metaqueries. arXiv:2504.06256, 2025.

Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Muller, Joe ¨ Penna, and Robin Rombach. Sdxl: Improving latent diffusion models for high-resolution image synthesis. arXiv:2307.01952, 2023.

Liao Qu, Huichao Zhang, Yiheng Liu, Xu Wang, Yi Jiang, Yiming Gao, Hu Ye, Daniel K Du, Zehuan Yuan, and Xinglong Wu. Tokenflow: Unified image tokenizer for multimodal understanding and generation. arXiv:2412.03069, 2024.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In ICML, 2021.

Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu, and Mark Chen. Hierarchical textconditional image generation with clip latents. arXiv:2204.06125, 2022.

Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Bjorn Ommer. High- ¨ resolution image synthesis with latent diffusion models. In CVPR, 2022.

Min Shi, Fuxiao Liu, Shihao Wang, Shijia Liao, Subhashree Radhakrishnan, Yilin Zhao, De-An Huang, Hongxu Yin, Karan Sapra, Yaser Yacoob, et al. Eagle: Exploring the design space for multimodal llms with mixture of encoders. arXiv, 2024a.

Weijia Shi, Xiaochuang Han, Chunting Zhou, Weixin Liang, Xi Victoria Lin, Luke Zettlemoyer, and Lili Yu. Llamafusion: Adapting pretrained language models for multimodal generation. arXiv:2412.15188, 2024b.

Keqiang Sun, Junting Pan, Yuying Ge, Hao Li, Haodong Duan, Xiaoshi Wu, Renrui Zhang, Aojun Zhou, Zipeng Qin, Yi Wang, et al. Journeydb: A benchmark for generative image understanding. In NeurIPS, 2023.

Peize Sun, Yi Jiang, Shoufa Chen, Shilong Zhang, Bingyue Peng, Ping Luo, and Zehuan Yuan. Autoregressive model beats diffusion: Llama for scalable image generation. arXiv:2406.06525, 2024a.

Quan Sun, Yufeng Cui, Xiaosong Zhang, Fan Zhang, Qiying Yu, Yueze Wang, Yongming Rao, Jingjing Liu, Tiejun Huang, and Xinlong Wang. Generative multimodal models are in-context learners. In CVPR, 2024b.

Hao Tang, Chenwei Xie, Haiyang Wang, Xiaoyi Bao, Tingyu Weng, Pandeng Li, Yun Zheng, and Liwei Wang. Ufo: A unified approach to fine-grained visual perception via open-ended language interface. arXiv:2503.01342, 2025.

Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv:2405.09818, 2024.

Peter Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Adithya Jairam Vedagiri IYER, Sai Charitha Akula, Shusheng Yang, Jihan Yang, Manoj Middepogu, Ziteng Wang, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. In NeurIPS, 2024a.

Shengbang Tong, David Fan, Jiachen Zhu, Yunyang Xiong, Xinlei Chen, Koustuv Sinha, Michael Rabbat, Yann LeCun, Saining Xie, and Zhuang Liu. Metamorph: Multimodal understanding and generation via instruction tuning. arXiv:2412.14164, 2024b.

Shengbang Tong, Zhuang Liu, Yuexiang Zhai, Yi Ma, Yann LeCun, and Saining Xie. Eyes wide shut? exploring the visual shortcomings of multimodal llms. In CVPR, 2024c.

Aaron Van Den Oord, Oriol Vinyals, et al. Neural discrete representation learning. In NeurIPS, 2017.

Chunwei Wang, Guansong Lu, Junwei Yang, Runhui Huang, Jianhua Han, Lu Hou, Wei Zhang, and Hang Xu. Illume: Illuminating your llms to see, draw, and self-enhance. arXiv:2412.06673, 2024a.

Haiyang Wang, Hao Tang, Li Jiang, Shaoshuai Shi, Muhammad Ferjad Naeem, Hongsheng Li, Bernt Schiele, and Liwei Wang. Git: Towards generalist vision transformer through universal language interface. In ECCV, 2024b.

Xinlong Wang, Xiaosong Zhang, Zhengxiong Luo, Quan Sun, Yufeng Cui, Jinsheng Wang, Fan Zhang, Yueze Wang, Zhen Li, Qiying Yu, et al. Emu3: Next-token prediction is all you need. arXiv:2409.18869, 2024c.

Yuhan Wang, Siwei Yang, Bingchen Zhao, Letian Zhang, Qing Liu, Yuyin Zhou, and Cihang Xie. Gpt-image-edit-1.5 m: A million-scale, gpt-generated image dataset. arXiv:2507.21033, 2025.

Chenyuan Wu, Pengfei Zheng, Ruiran Yan, Shitao Xiao, Xin Luo, Yueze Wang, Wanli Li, Xiyan Jiang, Yexin Liu, Junjie Zhou, et al. Omnigen2: Exploration to advanced multimodal generation. arXiv:2506.18871, 2025a.

Size Wu, Zhonghua Wu, Zerui Gong, Qingyi Tao, Sheng Jin, Qinyue Li, Wei Li, and Chen Change Loy. Openuni: A simple baseline for unified multimodal understanding and generation. arXiv:2505.23661, 2025b.

Size Wu, Wenwei Zhang, Lumin Xu, Sheng Jin, Zhonghua Wu, Qingyi Tao, Wentao Liu, Wei Li, and Chen Change Loy. Harmonizing visual representations for unified multimodal understanding and generation. arXiv:2503.21979, 2025c.

Yecheng Wu, Zhuoyang Zhang, Junyu Chen, Haotian Tang, Dacheng Li, Yunhao Fang, Ligeng Zhu, Enze Xie, Hongxu Yin, Li Yi, et al. Vila-u: a unified foundation model integrating visual understanding and generation. arXiv:2409.04429, 2024.

Shitao Xiao, Yueze Wang, Junjie Zhou, Huaying Yuan, Xingrun Xing, Ruiran Yan, Chaofan Li, Shuting Wang, Tiejun Huang, and Zheng Liu. Omnigen: Unified image generation. In CVPR, 2025.

Enze Xie, Junsong Chen, Junyu Chen, Han Cai, Haotian Tang, Yujun Lin, Zhekai Zhang, Muyang Li, Ligeng Zhu, Yao Lu, et al. Sana: Efficient high-resolution image synthesis with linear diffusion transformers. arXiv:2410.10629, 2024a.

Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, and Mike Zheng Shou. Show-o: One single transformer to unify multimodal understanding and generation. arXiv:2408.12528, 2024b.

Jinheng Xie, Zhenheng Yang, and Mike Zheng Shou. Show-o2: Improved native unified multimodal models. arXiv preprint arXiv:2506.15564, 2025.

Yang Ye, Xianyi He, Zongjian Li, Bin Lin, Shenghai Yuan, Zhiyuan Yan, Bohan Hou, and Li Yuan. Imgedit: A unified image editing dataset and benchmark. arXiv:2505.20275, 2025.

Qifan Yu, Wei Chow, Zhongqi Yue, Kaihang Pan, Yang Wu, Xiaoyang Wan, Juncheng Li, Siliang Tang, Hanwang Zhang, and Yueting Zhuang. Anyedit: Mastering unified high-quality image editing for any idea. In CVPR, 2025.

Weihao Yu, Zhengyuan Yang, Linjie Li, Jianfeng Wang, Kevin Lin, Zicheng Liu, Xinchao Wang, and Lijuan Wang. Mm-vet: Evaluating large multimodal models for integrated capabilities. arXiv:2308.02490, 2023.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In CVPR, 2024.

Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In ICCV, 2023.

Kai Zhang, Lingbo Mo, Wenhu Chen, Huan Sun, and Yu Su. Magicbrush: A manually annotated dataset for instruction-guided image editing. In NeurIPS, 2023.

Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 586–595, 2018.

Zechuan Zhang, Ji Xie, Yu Lu, Zongxin Yang, and Yi Yang. In-context edit: Enabling instructional image editing with in-context generation in large scale diffusion transformer. arXiv:2504.20690, 2025.

Haozhe Zhao, Xiaojian Shawn Ma, Liang Chen, Shuzheng Si, Rujie Wu, Kaikai An, Peiyu Yu, Minjia Zhang, Qing Li, and Baobao Chang. Ultraedit: Instruction-based fine-grained image editing at scale. In NeurIPS, 2024.

Chunting Zhou, Lili Yu, Arun Babu, Kushal Tirumala, Michihiro Yasunaga, Leonid Shamis, Jacob Kahn, Xuezhe Ma, Luke Zettlemoyer, and Omer Levy. Transfusion: Predict the next token and diffuse images with one multi-modal model. arXiv:2408.11039, 2024.

Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. Minigpt-4: Enhancing vision-language understanding with advanced large language models. arXiv:2304.10592, 2023.

Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Yuchen Duan, Hao Tian, Weijie Su, Jie Shao, et al. Internvl3: Exploring advanced training and test-time recipes for open-source multimodal models. arXiv:2504.10479, 2025.

# APPENDIX

# A IMPLEMENTATION DETAILS

# A.1 ARCHITECTURE

To enhance the alignment between image features and the LLM, the UniLIP architecture incorporates both the visual encoder (CLIP) and the projection layers between the CLIP and the LLM (e.g., the two-layer MLP in InternVL). Images are downsampled $2 8 \times$ ( $1 4 \times$ via CLIP, then $2 \times$ via pixel shuffle). Since a $2 8 \times$ upsampling decoder is unavailable, we use the closest option, a $3 2 \times$ decoder (DC-AE-f32c32), and interpolate the output to the original resolution. A three-layer MLP then bridges the dimensionality gap, projecting UniLIP’s high-dimensional features (e.g., 896 in 1B) down to the 32 dimensions accepted by the pixel decoder.

# A.2 TASK BALANCE

Since the amount of generative data is much larger than editing, we adjust the sampling ratio during joint training by setting the sampling proportion of editing data to ten times its data ratio. In this way, the sampling ratio of generative to editing data during training is approximately 2:1. During instruction tuning, we set the sampling proportion of editing data to three times its data ratio, making the sampling ratio of generation to editing data approximately 1:1.

# A.3 CLASSIFIER FREE GUIDANCE

We apply classifier-free guidance for both generation and editing. For generation, we nullify the text prompt with a probability of 0.1 during training. For editing, we follow Step1X-Edit (Liu et al., 2025) to nullify the text prompt with a probability of 0.1 during training but do not nullify the reference image. All tasks use a guidance scale of 4.5.

# A.4 ADVERSARIAL TRAINING

In the second stage, we enable adversarial training (Karras et al., 2019) after $2 0 0 \mathrm { k }$ steps, introducing a discriminator to improve the reconstruction fidelity. The training loss is formulated as follows:

$$
{ \mathcal { L } } _ { \mathrm { s t a g e 2 } } = { \mathcal { L } } _ { \mathrm { M S E } } + { \mathcal { L } } _ { \mathrm { L P I P S } } + \lambda { \mathcal { L } } _ { \mathrm { D i s t i l l } } + \lambda _ { G } { \mathcal { L } } _ { \mathrm { G A N } }
$$

where $\lambda _ { G }$ is the weight for the discriminator loss $\mathcal { L } _ { G A N }$ , which is implemented as a binary crossentropy (BCE) loss. We follow (Kim et al., 2025) to set the $\lambda _ { G }$ to 0.1.

# B ADDITIONAL MAIN RESULTS

# B.1 IMAGE RECONSTRUCTION

Both the 1B and 3B models employ InternViT-300M as the vision encoder and DC-AE as the pixel decoder, differing only in their intermediate MLP layers. In the 1B model, a two-layer MLP projects features from 1024 to 896 dimensions, followed by a three-layer MLP that maps them to 32 dimensions. The 3B model, in contrast, maps features from 1024 to 1536 dimensions before the final projection to 32. Therefore, the visual encoder and decoder parameters in the 1B and 3B models are very close, at 472M and 484M, respectively. The UniLIP in 3B model also achieves strong reconstruction performance, with an rFID of 0.35, a PSNR of 25.02, and an SSIM of 0.790.

# B.2 IMAGE GENERATION AND EDITING

We list full results of GenEval, WISE, and ImgEdit in Table 12, Table 13, Table 14.

# B.3 INFERENCE SPEED

As shown in Table 9, UniLIP is significantly faster at image generation than unified models with similar parameter counts, with all latencies measured on a single A100 GPU using the same text

![](images/1671555e646e970010903d1600a7bdc3386a016b0f3d4c104332fa375741f316.jpg)  
Figure 6: Loss and performance curve in reconstruction training.

Table 9: Inference latency (s) comparison.   

<table><tr><td>Model</td><td>Type</td><td>Resolution</td><td>Steps</td><td>Latency</td></tr><tr><td>Janus-Pro-1B</td><td>AR</td><td>384</td><td>576</td><td>8.5</td></tr><tr><td>Harmon-1.5B</td><td>MAR</td><td>448</td><td>64</td><td>46.1</td></tr><tr><td>BLIP3-0-4B</td><td>Diff.</td><td>448</td><td>30+50</td><td>5.1</td></tr><tr><td>UniLIP-1B</td><td>Diff.</td><td>448</td><td>20</td><td>1.4</td></tr><tr><td>UniLIP-3B</td><td>Diff.</td><td>448</td><td>20</td><td>1.7</td></tr></table>

Table 10: Ablation of training stages.   

<table><tr><td colspan="3">Stage</td><td>GenEval</td><td>WISE</td><td>ImgEdit</td></tr><tr><td>1</td><td>2°</td><td>3</td><td>0.87</td><td>0.53</td><td>3.77</td></tr><tr><td>X √</td><td>X</td><td>·</td><td>0.84</td><td>0.49</td><td>3.58</td></tr><tr><td></td><td></td><td></td><td>0.69</td><td>0.48</td><td>3.75</td></tr><tr><td>?</td><td>：</td><td>×</td><td>0.88</td><td>0.56</td><td>3.81</td></tr></table>

prompt. Compared to autoregressive methods, UniLIP requires far fewer iterations (steps). Furthermore, unlike BLIP3-o’s complex, two-stage diffusion process, UniLIP generates images directly from its features via a lightweight pixel decoder, yielding a substantial speed advantage.

# C MORE ABLATIONS

# C.1 RECONSTRUCTION TRAINING CURVE

Figure 6 shows the stage two $( 2 2 4 \mathbf { x } 2 2 4 )$ training curves. Initially, the distillation loss rises sharply, suggesting interference with original understanding capabilities. After that, this loss consistently drops, while the understanding performance steadily improves to match the start level. Meanwhile, reconstruction loss remains stable and rFID steadily decreases (with a sharp drop at $2 0 0 \mathrm { k }$ steps due to adversarial training). We attribute this to the low information capacity required for expressing pixel details. For instance, a standard dimension of VAE is only 16, significantly smaller than CLIP. This allows strong reconstruction by making only slight adjustments to the original CLIP features (as evidenced by the distillation loss of 0.02). As a result, UniLIP effectively balances the dual objectives of understanding and reconstruction.

# C.2 GENERATION AND EDITING TRAINING STAGE

The training stage ablation in Table 10 confirms that all stages are essential. The third instructiontuning stage significantly improves GenEval scores due to its dataset’s similar prompt style. The second stage primarily affects WISE and ImgEdit, highlighting the need for both extensive pretraining and high-quality editing data. Finally, the initial alignment stage is also important, likely because it prevents the randomly initialized connector from disrupting pretrained capabilities.

# C.3 DISTILLATION LOSS

Table 11 ablates the distillation loss type and weight. At a fixed weight, MSE is most effective for preserving understanding, while cosine loss is least effective because it only penalizes differences in feature direction. Regarding weighting, low values are detrimental to understanding, yet high values offer no significant gains, likely due to overfitting that degrades generalization and reconstruction. Therefore, MSE with a weight of 1.0 achieves the optimal trade-off.

Table 11: Ablation of distillation loss types and weights.   

<table><tr><td rowspan="2">Type</td><td rowspan="2">Weight</td><td colspan="3">Reconstruction</td><td colspan="5">Understanding</td></tr><tr><td>rFID↓</td><td>PSNR↑</td><td>SSIM↑</td><td>MME-P↑</td><td>MMBench↑</td><td>MMVP↑</td><td>AI2D个</td><td>TextVQA↑</td></tr><tr><td>L1</td><td>1.0</td><td>0.32</td><td>24.55</td><td>0.786</td><td>1496</td><td>72.5</td><td>68.3</td><td>69.8</td><td>74.1</td></tr><tr><td>Cosine</td><td>1.0</td><td>0.35</td><td>24.82</td><td>0.798</td><td>1492</td><td>72.2</td><td>67.3</td><td>69.4</td><td>73.6</td></tr><tr><td>MSE</td><td>1.0</td><td>0.31</td><td>24.62</td><td>0.788</td><td>1499</td><td>72.6</td><td>68.7</td><td>70.7</td><td>74.7</td></tr><tr><td>MSE</td><td>0.1</td><td>0.28</td><td>25.03</td><td>0.801</td><td>1486</td><td>71.7</td><td>67.0</td><td>69.5</td><td>73.5</td></tr><tr><td>MSE</td><td>5.0</td><td>0.42</td><td>24.28</td><td>0.774</td><td>1511</td><td>72.8</td><td>68.3</td><td>70.6</td><td>74.3</td></tr></table>

# D QUALITATIVE COMPARISONS

# D.1 IMAGE RECONSTRUCTION

Figure 7 illustrates UniLIP’s superior reconstruction against other methods. Pairing a simple pixel decoder with frozen CLIP yields blurry outputs (third column). While Emu2 (Sun et al., 2024b) generates clearer images by conditioning a diffusion model on CLIP features, it sacrifices consistency due to CLIP’s inherent information loss, evidenced by altered clock digits. TokenFlow (Qu et al., 2024) also exhibits blurring on faces and text because of information loss from feature quantization. Conversely, UniLIP employs a carefully designed training strategy for CLIP and preserves continuous features, enabling it to deliver reconstruction quality matching DC-AE (Chen et al., 2024b).

# D.2 IMAGE GENERATION

Figure 8 shows the qualitative comparisons of image generation. UniLIP accurately renders positional relationships and clear faces (first row), unlike Harmon (Wu et al., 2025c) (reversed positions) or other models (distortions/obscured faces). Our semantic reasoning excels in the fourth row, uniquely generating “the fastest land animal.” Furthermore, UniLIP demonstrates superior aesthetic sensibility, with its final row output more faithfully capturing Monet’s style than other methods.

# D.3 IMAGE EDITING

Figure 9 highlights UniLIP’s superior editing, excelling in instruction adherence and consistency. For instance, UniLIP uniquely extracts the motorcycle correctly in the third row, where other models revert or erase the object. It also generates more natural content: in the final row, UniLIP seamlessly inpaints the erased car area based on background context, avoiding other models’ prominent blurring artifacts and yielding a much more natural result.

# D.4 ABLATION OF REFERENCE IMAGE ENCODER

Figure 10 compares the editing results of CLIP and UniLIP. While CLIP successfully follows the editing instruction, it struggles to preserve the subject’s identity, texture, and background. In contrast, UniLIP leverages reconstruction training to overcome this limitation, achieving greater fidelity.

# E LIMITATION AND FUTURE WORK

Currently, the scale of UniLIP is limited to 3B, which is significantly smaller than models like Step1X-Edit (19B) and Qwen-Image (28B). Besides, UniLIP can only support $4 4 8 \times 4 4 8$ resolution. These limitations result in subpar performance on text rendering and editing, a common flaw in many existing approaches (Xie et al., 2025; Wu et al., 2025b; Han et al., 2025). In the future, we will further scale up the model size and resolution to enhance text rendering-related tasks.

# F THE USE OF LARGE LANGUAGE MODELS

During the preparation of this manuscript, we utilize Large Language Models (LLMs) solely for the purpose of language polishing, grammar correction, and improving readability. All core research aspects, including ideation, data analysis, and the formulation of conclusions, are conducted entirely by the authors. The authors take full responsibility for the final content of the manuscript.

![](images/42f9ff8d5197b4ca7e9a69363027ea9e8b91bffb3bc1b632b250084d724a7e57.jpg)  
Figure 7: Qualitative comparison of image reconstruction.

![](images/d447e9bc1a89aca9c5c7a1e7a1611620519335ac80aa0e4f38b58ab8fce78571.jpg)

A photo of a skateboard above a person.

![](images/38a6dca848221f800ba2f394866d1843888052c7d758d7da9d21a536ecee187c.jpg)

A photo of a pink stop sign.

![](images/45325b971ae9955ebaa73f5fc46f623ac32c9f79407ca7175f748841ac2d44bd.jpg)

An image of a circular emblem representing balance and harmony in Taoist philosophy.

![](images/e3fe62d65de2d90ca1e61c8c4c9b2dc6c267672256e88a77b6bfd512608a3a01.jpg)

The fastest land animal.

![](images/a21eba49a83e5b79840b594ec1aed07d092a1c9ed32cf14414a25bfaf1093eb5.jpg)

An abstract painting in the style of Jackson Pollock.

![](images/604987472ff91f1bb8c25c3bfdb2453d531b0d1cb527391552be65849d95e803.jpg)

Energy drink with sliced fruit, berries and raindrops

![](images/386636f59a4490690eed90d24cb3a134ce11530029daeea4b7fdf65c72a537d8.jpg)

A little fluffy tiger catched in a glascube roaring and sitting in grass ,background wild nature and a waterfall.

![](images/a269959d5fdf8f5d7bbebc5e1a1c1d90c1b6a7e29862cb8521197a4e3611fbfd.jpg)  
Figure 8: Qualitative comparison of text-to-image generation.

A sleeping cat with a summer straw hat in a English garden full of spring flowers, ambience like in the works of Beatrix potter, full of color, Claude Monet style.

![](images/be97b02785802a1da06575ba8995300d40bd814d6b811465e871a29f229a3a99.jpg)

Replace the dog in the image with a large pineapple while keeping it seated and wearing the same goggles.

![](images/ff6bb6dbd3b2b7b8d3ae524f9e844e7b1e46b13f20fb571d8002148e3fbf30ef.jpg)

Replace the red trams in the image with yellow school buses.

![](images/b6012c018f9247e1d435863ad0dbf3b3754cec269b0db8afad784d15df3cbc8d.jpg)

Extract the red motorcycle parked on the concrete surface in the image.

![](images/5699a9cfeb04af6ef84f60c8f31f9e491cc4a4408156e349ec65e98af2db189d.jpg)

Add a small wooden cabin with a chimney near the edge of the forest on the right side of the image.

![](images/0e5a121e60e3719a45d0326a51205d60b344fd64a44cfb34e369b268bddde328.jpg)

Change the concert stage background to a beach setting.

![](images/7049a663f9d10da3d450a9785c5e023fdc19aec93aaea32592056566d95c584c.jpg)

Change the indoor showroom environment in the picture to a cozy children's bedroom with colorful wall murals and plush carpets.

![](images/d7575c4e7cd84c85b8142ef17398b01f8efe80a941d8060216b8f88ef839baa6.jpg)  
Add a flower garden surrounding the shed and change the trees in the background to blossom trees.

![](images/c669af1bdc99561311828f19a2807264772acbc5e9928c9818c5413511514301.jpg)  
Figure 9: Qualitative comparison of image editing.

Remove the camper van in the image and make the surrounding forest more seamless.

Table 12: Evaluation of text-to-image generation ability on GenEval benchmark.   

<table><tr><td>Model</td><td>Single Obj.</td><td>Two Obj.</td><td>Counting</td><td>Colors</td><td>Position</td><td>Color Attri.</td><td>Overall</td></tr><tr><td>Gen. Only</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>DALLE-2 (Ramesh et al.,2022)</td><td>0.94</td><td>0.66</td><td>0.49</td><td>0.77</td><td>0.10</td><td>0.19</td><td>0.52</td></tr><tr><td>SDv2.1 (Rombach et al.,2022)</td><td>0.98</td><td>0.51</td><td>0.44</td><td>0.85</td><td>0.07</td><td>0.17</td><td>0.50</td></tr><tr><td>DALLE-3 (Betker et al.,2023)</td><td>0.96</td><td>0.87</td><td>0.47</td><td>0.83</td><td>0.43</td><td>0.45</td><td>0.67</td></tr><tr><td>SDXL (Podell et al., 2023)</td><td>0.98</td><td>0.74</td><td>0.39</td><td>0.85</td><td>0.15</td><td>0.23</td><td>0.55</td></tr><tr><td>FLUX.i-dev (Labs,2023)</td><td>0.98</td><td>0.93</td><td>0.75</td><td>0.93</td><td>0.68</td><td>0.65</td><td>0.82</td></tr><tr><td>PixArt-α (Chen et al.,2024a)</td><td>0.98</td><td>0.50</td><td>0.44</td><td>0.80</td><td>0.08</td><td>0.07</td><td>0.48</td></tr><tr><td>Emu3-Gen (Wang et al.,2024c)</td><td>0.98</td><td>0.71</td><td>0.34</td><td>0.81</td><td>0.17</td><td>0.21</td><td>0.54</td></tr><tr><td>SD3-Medium (Esser et al.,2024)</td><td>0.99</td><td>0.94</td><td>0.72</td><td>0.89</td><td>0.33</td><td>0.60</td><td>0.74</td></tr><tr><td>Sana-1.6B (Xie et al.,2024a)</td><td>0.99</td><td>0.77</td><td>0.62</td><td>0.82</td><td>0.21</td><td>0.47</td><td></td></tr><tr><td>Und.and Gen.</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>LWM-7B (Liu et al.,2024b)</td><td>0.93</td><td>0.41</td><td>0.46</td><td>0.79</td><td>0.09</td><td>0.15</td><td>0.47</td></tr><tr><td>SEED-X-13B (Ge et al.,2024)</td><td>0.97</td><td>0.58</td><td>0.26</td><td>0.80</td><td>0.19</td><td>0.14</td><td>0.49</td></tr><tr><td>TokenFlow-XL (Qu et al.,2024)</td><td>0.95</td><td>0.60</td><td>0.41</td><td>0.81</td><td>0.16</td><td>0.24</td><td>0.55</td></tr><tr><td>ILLUME(Wang et al.,2024a)</td><td>0.99</td><td>0.86</td><td>0.45</td><td>0.71</td><td>0.39</td><td>0.28</td><td>0.61</td></tr><tr><td>ILLUME+ (Huang et al.,2025)</td><td>0.99</td><td>0.88</td><td>0.62</td><td>0.84</td><td>0.42</td><td>0.53</td><td>0.72</td></tr><tr><td>Emu3-Gen-8B (Wang et al.,2024c)</td><td>0.99</td><td>0.81</td><td>0.42</td><td>0.80</td><td>0.49</td><td>0.45</td><td>0.66</td></tr><tr><td>Janus-Pro-7B(Chen et al.,2025c)</td><td>0.99</td><td>0.89</td><td>0.59</td><td>0.90</td><td>0.79</td><td>0.66</td><td>0.80</td></tr><tr><td>MetaQuery-B (Pan et al.,2025)</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.74</td></tr><tr><td>MetaQuery-XL (Pan et al.,2025)</td><td>-</td><td>-</td><td>=</td><td>-</td><td>-</td><td>-</td><td>0.80</td></tr><tr><td>Harmon-1.5B (Wu et al.,2025c)</td><td>0.99</td><td>0.86</td><td>0.66</td><td>0.85</td><td>0.74</td><td>0.48</td><td>0.76</td></tr><tr><td>BLIP3-o-4B (Chen et al.,2025a)</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.81</td></tr><tr><td>BLIP3-o-8B (Chen et al.,2025a)</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.84</td></tr><tr><td>BAGEL (Deng et al., 2025)</td><td>0.99</td><td>0.94</td><td>0.81</td><td>0.88</td><td>0.64</td><td>0.63</td><td>0.82</td></tr><tr><td>OpenUni-B (Wu et al.,2025b)</td><td>0.99</td><td>0.91</td><td>0.74</td><td>0.90</td><td>0.77</td><td>0.73</td><td>0.84</td></tr><tr><td>OpenUni-L(Wu et al.,2025b)</td><td>0.99</td><td>0.91</td><td>0.77</td><td>0.90</td><td>0.75</td><td>0.76</td><td>0.85</td></tr><tr><td>Tar (Han et al.,2025)</td><td>0.98</td><td>0.92</td><td>0.83</td><td>0.85</td><td>0.80</td><td>0.65</td><td>0.84</td></tr><tr><td>UniLIP-1B</td><td>0.99</td><td>0.92</td><td>0.83</td><td>0.91</td><td>0.83</td><td>0.80</td><td>0.88</td></tr><tr><td>UniLIP-3B</td><td>1</td><td>0.95</td><td>0.84</td><td>0.91</td><td>0.86</td><td>0.84</td><td>0.90</td></tr></table>

Table 13: Comparison of world knowledge reasoning on WISE.   

<table><tr><td>Model</td><td>Cultural</td><td>Time</td><td>Space</td><td>Biology</td><td>Physics</td><td>Chemistry.</td><td>Overall</td></tr><tr><td>Gen. Only</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>SDv1.5 (Rombach et al., 2022)</td><td>0.34</td><td>0.35</td><td>0.32</td><td>0.28</td><td>0.29</td><td>0.21</td><td>0.32</td></tr><tr><td>SDXL (Podell et al.,2023)</td><td>0.43</td><td>0.48</td><td>0.47</td><td>0.44</td><td>0.45</td><td>0.27</td><td>0.43</td></tr><tr><td>FLUX.1-dev (Labs,2023)</td><td>0.48</td><td>0.58</td><td>0.62</td><td>0.42</td><td>0.51</td><td>0.35</td><td>0.50</td></tr><tr><td>PixArt-α (Chen et al.,2024a)</td><td>0.45</td><td>0.50</td><td>0.48</td><td>0.49</td><td>0.56</td><td>0.34</td><td>0.47</td></tr><tr><td>SD3.5-large (Esser et al.,2024)</td><td>0.44</td><td>0.50</td><td>0.58</td><td>0.44</td><td>0.52</td><td>0.31</td><td>0.46</td></tr><tr><td>Playground-v2.5 (Li et al.,2024c)</td><td>0.49</td><td>0.58</td><td>0.55</td><td>0.43</td><td>0.48</td><td>0.33</td><td>0.49</td></tr><tr><td>Und. and Gen.</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>VILA-U-7B (Wu et al.,2024)</td><td>0.26</td><td>0.33</td><td>0.37</td><td>0.35</td><td>0.39</td><td>0.23</td><td>0.31</td></tr><tr><td>Janus-Pro-7B (Chen et al.,2025c)</td><td>0.30</td><td>0.37</td><td>0.49</td><td>0.36</td><td>0.42</td><td>0.26</td><td>0.35</td></tr><tr><td>Emu3-Gen-8B (Wang et al.,2024c)</td><td>0.34</td><td>0.45</td><td>0.48</td><td>0.41</td><td>0.45</td><td>0.27</td><td>0.39</td></tr><tr><td>MetaQuery-B (Pan et al.,2025)</td><td>0.44</td><td>0.49</td><td>0.58</td><td>0.41</td><td>0.49</td><td>0.34</td><td>0.46</td></tr><tr><td>MetaQuery-XL (Pan et al., 2025)</td><td>0.56</td><td>0.55</td><td>0.62</td><td>0.49</td><td>0.63</td><td>0.41</td><td>0.55</td></tr><tr><td>Harmon-1.5B (Wu et al.,2025c)</td><td>0.38</td><td>0.48</td><td>0.52</td><td>0.37</td><td>0.44</td><td>0.29</td><td>0.41</td></tr><tr><td>BLIP3-o-4B (Chen et al.,2025a)</td><td>1</td><td>1</td><td>1</td><td>-</td><td>1</td><td>-</td><td>0.50</td></tr><tr><td>BLIP3-o-4B (Chen et al.,2025a)</td><td>-</td><td>-</td><td>1</td><td>1</td><td>1</td><td>-</td><td>0.62</td></tr><tr><td>BAGEL (Deng et al., 2025)</td><td>0.44</td><td>0.55</td><td>0.68</td><td>0.44</td><td>0.60</td><td>0.39</td><td>0.52</td></tr><tr><td>OpenUni-B (Wu et al.,2025b)</td><td>0.37</td><td>0.45</td><td>0.58</td><td>0.39</td><td>0.50</td><td>0.30</td><td>0.43</td></tr><tr><td>OpenUni-L (Wu et al.,2025b)</td><td>0.51</td><td>0.49</td><td>0.64</td><td>0.48</td><td>0.63</td><td>0.35</td><td>0.52</td></tr><tr><td>UniLIP-1B</td><td>0.54</td><td>0.58</td><td>0.70</td><td>0.50</td><td>0.62</td><td>0.46</td><td>0.56</td></tr><tr><td>UniLIP-3B</td><td>0.66</td><td>0.60</td><td>0.70</td><td>0.60</td><td>0.68</td><td>0.43</td><td>0.63</td></tr></table>

Table 14: Evaluation of image editing ability on ImgEdit benchmark.   

<table><tr><td>Model</td><td>Add</td><td>Adj.</td><td>Ext.</td><td>Repl.</td><td>Rmv.</td><td>Bkg.</td><td>Style</td><td>Hyb.</td><td>Act.</td><td>Overall</td></tr><tr><td>GPT-4o (OpenAI, 2025)</td><td>4.61</td><td>4.33</td><td>2.9</td><td>4.35</td><td>3.66</td><td>4.57</td><td>4.93</td><td>3.96</td><td>4.89</td><td>4.20</td></tr><tr><td>MagicBrush (Zhang et al.,2023)</td><td>2.84</td><td>1.58</td><td>1.51</td><td>1.97</td><td>1.58</td><td>1.75</td><td>2.38</td><td>1.62</td><td>1.22</td><td>1.90</td></tr><tr><td>Instruct-P2P (Brooks et al., 2023)</td><td>2.45</td><td>1.83</td><td>1.44</td><td>2.01</td><td>1.50</td><td>1.44</td><td>3.55</td><td>1.20</td><td>1.46</td><td>1.88</td></tr><tr><td>AnyEdit (Yu et al., 2025)</td><td>3.18</td><td>2.95</td><td>1.88</td><td>2.47</td><td>2.23</td><td>2.24</td><td>2.85</td><td>1.56</td><td>2.65</td><td>2.45</td></tr><tr><td>UltraEdit (Zhao et al., 2024)</td><td>3.44</td><td>2.81</td><td>2.13</td><td>2.96</td><td>1.45</td><td>2.83</td><td>3.76</td><td>1.91</td><td>2.98</td><td>2.70</td></tr><tr><td>OmniGen (Xiao et al., 2025)</td><td>3.47</td><td>3.04</td><td>1.71</td><td>2.94</td><td>2.43</td><td>3.21</td><td>4.19</td><td>2.24</td><td>3.38</td><td>2.96</td></tr><tr><td>Step1X-Edit (Liu et al., 2025)</td><td>3.88</td><td>3.14</td><td>1.76</td><td>3.40</td><td>2.41</td><td>3.16</td><td>4.63</td><td>2.64</td><td>2.52</td><td>3.06</td></tr><tr><td>ICEdit (Zhang et al.,2025)</td><td>3.58</td><td>3.39</td><td>1.73</td><td>3.15</td><td>2.93</td><td>3.08</td><td>3.84</td><td>2.04</td><td>3.68</td><td>3.05</td></tr><tr><td>BAGEL (Deng et al.,2025)</td><td>3.56</td><td>3.31</td><td>1.70</td><td>3.30</td><td>2.62</td><td>3.24</td><td>4.49</td><td>2.38</td><td>4.17</td><td>3.20</td></tr><tr><td>UniWorld-V1 (Lin et al.,2025a)</td><td>3.82</td><td>3.64</td><td>2.27</td><td>3.47</td><td>3.24</td><td>2.99</td><td>4.21</td><td>2.96</td><td>2.74</td><td>3.26</td></tr><tr><td>Janus-4o (Chen et al.,2025b)</td><td>3.60</td><td>3.25</td><td>2.28</td><td>3.27</td><td>2.28</td><td>3.32</td><td>4.47</td><td>2.74</td><td>4.13</td><td>3.26</td></tr><tr><td>OmniGen2 (Wu et al.,2025a)</td><td>3.57</td><td>3.06</td><td>1.77</td><td>3.74</td><td>3.20</td><td>3.57</td><td>4.81</td><td>2.52</td><td>4.68</td><td>3.44</td></tr><tr><td>UniLIP-1B</td><td>4.11</td><td>3.58</td><td>1.94</td><td>4.30</td><td>3.97</td><td>4.00</td><td>4.87</td><td>3.17</td><td>4.35</td><td>3.81</td></tr><tr><td> UniLIP-3B</td><td>4.29</td><td>3.90</td><td>2.22</td><td>4.44</td><td>4.10</td><td>4.14</td><td>4.80</td><td>3.04</td><td>4.55</td><td>3.94</td></tr></table>

![](images/6346013bfe0c12701e725957320ee17e8e432f5c1cbd72c51fa33cfd1acb356e.jpg)

Change the dragon to blue.

Replace the animal in the image with a cat.

![](images/f82e0a148811da31f31e61399fdbba29754df06a0f2d84f8d59ed2a928529623.jpg)

Remove the person in the foreground of the image. Turn the tree branches into a witch’s magic wand.   
Figure 10: Qualitative comparison between CLIP and UniLIP as reference image encoder.