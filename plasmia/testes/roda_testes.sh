# Todos os testes, em levas paralelas (~2 min). Rodar na pasta trabalho/: bash dev/roda_testes.sh   (uma leva: bash dev/roda_testes.sh puro ia)
A=${A:-../amb/Scripts/python.exe}; V=${V:-/c/APLICATIVOS/see-through/venv/Scripts/python.exe}; export PYTHONUTF8=1 PYTHONIOENCODING=utf-8; T=$(mktemp -d)
r(){ local n=$1; shift; timeout 170 "$@" </dev/null >$T/$n.txt 2>&1; local c=$?; echo "$([ $c = 0 ] && echo OK || echo FALHOU) $n: $(tail -1 $T/$n.txt | cut -c1-160)" | tee -a $T/tudo; }
um(){ case $1 in devolve|paleta) CUDA_VISIBLE_DEVICES=-1 r $1 "$V" dev/teste_$1.py;; vaivem) r $1 "$V" dev/teste_$1.py;; *) r $1 "$A" dev/teste_$1.py;; esac; }
L="${*:-puro servidor ia partes par grande acessorio penteado olhos desgruda maos encaixa acertos fatia mao prova pedido pedir devolve paleta vaivem}"; n=0
for t in $L; do um $t & n=$((n+1)); [ $((n%5)) = 0 ] && wait; done; wait
echo "$(grep -c ^OK $T/tudo) OK, $(grep -c ^FALHOU $T/tudo) com falha (saidas em $T)"; ! grep -q ^FALHOU $T/tudo
